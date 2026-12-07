import json
import types

import numpy as np
import pytest
from rlt_online_rl.replay import TransitionSource

from . import rlt_trossen_env as env_mod

CAMERAS = ("cam_high", "cam_right_wrist")


class FakeBridge:
    """Answers the bridge commands in memory; records every command and executed chunk."""

    def __init__(self, keys=(), stall_after=None):
        self.keys = list(keys)
        self.stall_after = stall_after
        self.calls = []
        self.executed = []

    def infer(self, obs):
        cmd = obs["cmd"]
        self.calls.append(cmd)
        if cmd == "observe":
            return {
                "state": np.arange(14, dtype=np.float32),
                "images": {cam: np.full((3, 480, 640), 7, dtype=np.uint8) for cam in CAMERAS},
            }
        if cmd == "reset":
            return {}
        if cmd == "execute":
            actions = np.asarray(obs["actions"])
            self.executed.append(actions)
            n = len(actions) if self.stall_after is None else self.stall_after
            return {
                "sent": actions[:n],
                "states": np.ones((n, 14), dtype=np.float32),
                "limit_clips": 0,
                "cap_clamps": 0,
                "stall": -1 if self.stall_after is None else 3,
            }
        if cmd == "label":
            return {"key": self.keys.pop(0) if self.keys else ""}
        raise AssertionError(cmd)


def _plan(deviation=0.0, source=TransitionSource.RL):
    refs = np.zeros((10, 7), dtype=np.float32)
    return types.SimpleNamespace(
        action_chunk=refs + deviation,
        ref_chunk=refs,
        source=int(source),
        actor_param_version=3,
        start_features=None,
    )


def _env(tmp_path, bridge, **overrides):
    cfg = {"bridge": "x:1", "time_limit_s": 60, "cap": [0.1] * 7, "abort": [0.3] * 7}
    cfg.update(overrides)
    path = tmp_path / "env.json"
    path.write_text(json.dumps(cfg))
    return env_mod.TrossenChunkEnv(str(path), port=bridge)


def _run(env, plan):
    return env.execute_chunk(control_hz=30.0, policy_planner=lambda _obs, _step: plan)


def _hand_over(env):
    """One VLA-prefix chunk during which the operator presses c (the bridge's next label key must be "c")."""
    _, _, done, info = _run(env, _plan(0.05))
    assert not done and info["drop_transition"]


def test_limit_chunk():
    refs = np.zeros((2, 7))
    actions = np.full((2, 7), 0.05)
    actions[1, 2] = 0.2
    clipped, count, abort = env_mod.limit_chunk(actions, refs, np.full(7, 0.1), np.full(7, 0.3))
    assert count == 1 and clipped[1, 2] == pytest.approx(0.1) and not abort
    assert env_mod.limit_chunk(actions * 2, refs, np.full(7, 0.1), np.full(7, 0.3))[2]


def test_vla_prefix_then_handover_then_success(tmp_path):
    bridge = FakeBridge(keys=["", "c", "", "s"])
    env = _env(tmp_path, bridge, chunk_log=str(tmp_path / "chunks.jsonl"))
    obs = env.reset()
    assert obs["state"].shape == (14,)
    assert obs["images"]["cam_high"].shape == (3, 224, 224)
    assert bridge.calls[:2] == ["reset", "observe"]

    for _ in range(2):  # prefix: the VLA reference runs, nothing is stored, even if the actor deviates
        _, rewards, done, info = _run(env, _plan(0.05))
        assert not done and info["drop_transition"] and info["source"] == int(TransitionSource.BASE)
    np.testing.assert_array_equal(bridge.executed[0], 0.0)

    _, rewards, done, info = _run(env, _plan(0.05))
    assert not done and not info["drop_transition"] and info["source"] == int(TransitionSource.RL)
    np.testing.assert_allclose(bridge.executed[2], 0.05)
    _, rewards, done, info = _run(env, _plan(0.05))
    assert done and info["success"] == 1 and rewards[-1] == 1.0
    trace = info["step_trace"]
    assert len(trace) == 10 and trace[-1]["done"] and not trace[0]["done"]
    assert trace[1]["observation"]["images"] is trace[0]["observation"]["images"]  # stored once per chunk
    lines = [json.loads(line) for line in (tmp_path / "chunks.jsonl").read_text().splitlines()]
    assert [line["phase"] for line in lines] == ["prefix", "prefix", "critical", "critical"]
    assert [line["end"] for line in lines] == [None, None, None, "success"]


def test_label_before_handover_ends_without_data(tmp_path):
    env = _env(tmp_path, FakeBridge(keys=["s"]))
    env.reset()
    _, rewards, done, info = _run(env, _plan(0.05))
    assert done and info["drop_transition"] and info["success"] == 0 and sum(rewards) == 0
    assert info["end"] == "ended before handover"


def test_cap_clips_the_executed_chunk(tmp_path):
    bridge = FakeBridge(keys=["c", "f"])
    env = _env(tmp_path, bridge)
    env.reset()
    _hand_over(env)
    _, _, done, info = _run(env, _plan(0.2))
    np.testing.assert_allclose(bridge.executed[1], 0.1)
    assert done and info["success"] == 0 and info["end"] == "failure"


def test_abort_ends_the_episode_without_motion(tmp_path):
    bridge = FakeBridge(keys=["c", "s"])
    env = _env(tmp_path, bridge)
    env.reset()
    _hand_over(env)
    _, rewards, done, info = _run(env, _plan(0.5))
    assert bridge.calls.count("execute") == 1  # only the prefix chunk moved the arm
    assert done and info["end"] == "abort" and info["success"] == 0 and sum(rewards) == 0


def test_actor_chunk_refused_without_cap(tmp_path):
    env = _env(tmp_path, FakeBridge(keys=["c"]), cap=None, abort=None)
    env.reset()
    _hand_over(env)  # the VLA prefix needs no cap
    with pytest.raises(RuntimeError, match="cap and abort"):
        _run(env, _plan(0.05))
    _, _, done, _ = _run(env, _plan(0.0, source=TransitionSource.BASE))  # the VLA alone may act
    assert not done


def test_base_trial_executes_the_reference(tmp_path):
    plan_file = tmp_path / "plan.jsonl"
    plan_file.write_text('{"trial": 1, "reset_id": 4, "condition": "base"}\n')
    bridge = FakeBridge(keys=["c", "s"])
    env = _env(tmp_path, bridge, eval_plan=str(plan_file))
    env.reset()
    _hand_over(env)
    _, _, _, info = _run(env, _plan(0.05))
    np.testing.assert_array_equal(bridge.executed[1], 0.0)
    assert info["source"] == int(TransitionSource.BASE) and info["success"] == 1
    with pytest.raises(RuntimeError, match="plan finished"):
        env.reset()


def test_stall_ends_the_episode_and_time_limit_counts_from_handover(tmp_path):
    env = _env(tmp_path, FakeBridge(stall_after=4))
    env.reset()
    _, _, done, info = _run(env, _plan(0.05))
    assert done and info["end"] == "stall" and len(info["step_trace"]) == 10

    env = _env(tmp_path, FakeBridge(keys=["c"]), time_limit_s=0)
    env.reset()
    _hand_over(env)  # no time limit during the prefix
    _, _, done, info = _run(env, _plan(0.05))
    assert done and info["end"] == "timeout"
