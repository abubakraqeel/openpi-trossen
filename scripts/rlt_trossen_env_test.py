import json
import types

import numpy as np
import pytest
from rlt_online_rl.replay import TransitionSource

from . import rlt_trossen_env as env_mod

CAMERAS = ("cam_high", "cam_right_wrist")


class FakeBridge:
    """Answers the bridge commands in memory; records every command and executed chunk."""

    def __init__(self, keys=(), stall_after=None, regrasp_result=None, exec_state=None):
        self.keys = list(keys)
        self.stall_after = stall_after
        self.calls = []
        self.executed = []
        self.poses = []
        self.videos = []
        self.regrasps = []
        self.reset_obs = []
        self.regrasp_result = regrasp_result or {"held": True, "keep": True}
        self.exec_state = np.ones(14, dtype=np.float32) if exec_state is None else np.asarray(exec_state, np.float32)

    def infer(self, obs):
        cmd = obs["cmd"]
        self.calls.append(cmd)
        if cmd == "video_stop":
            return {"error": None, "cameras": {"cam_high": {"frames": 30}}}
        if cmd == "reset" and obs.get("video"):
            self.videos.append(obs["video"])
        if cmd == "reset":
            self.reset_obs.append(obs)
        if cmd == "regrasp":
            self.regrasps.append(obs)
            return self.regrasp_result
        if cmd == "observe":
            return {
                "state": np.arange(14, dtype=np.float32),
                "images": {cam: np.full((3, 480, 640), 7, dtype=np.uint8) for cam in CAMERAS},
            }
        if cmd == "reset":
            if obs.get("pose") is None:
                return {}
            self.poses.append(np.asarray(obs["pose"]))
            return {"held": True, "pose": np.asarray(obs["pose"]) + 0.001, "gripper_effort": 2.0,
                    "gripper_external_effort": -0.5}
        if cmd == "execute":
            actions = np.asarray(obs["actions"])
            self.executed.append(actions)
            n = len(actions) if self.stall_after is None else self.stall_after
            return {
                "sent": actions[:n],
                "states": np.repeat(self.exec_state[None], n, axis=0),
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


POSE = [0.8, 2.3, 1.9, -1.2, 0.0, -0.7, 0.0099]
JITTER = [0.02, 0.03, 0.03, 0.03, 0.03, 0.0]


def _critical_env(tmp_path, bridge, **overrides):
    cfg = {"start": "critical", "critical_start_pose": POSE, "critical_start_jitter": JITTER, "seed": 7}
    cfg.update(overrides)
    return _env(tmp_path, bridge, **cfg)


def test_critical_start_stores_the_first_chunk_and_logs_the_reset(tmp_path):
    bridge = FakeBridge(keys=["c", "s"])
    env = _critical_env(tmp_path, bridge, chunk_log=str(tmp_path / "chunks.jsonl"))
    env.reset()
    assert bridge.calls[:2] == ["reset", "observe"]
    _, _, done, info = _run(env, _plan(0.05))  # c is ignored: already critical
    assert not done and not info["drop_transition"] and info["source"] == int(TransitionSource.RL)
    np.testing.assert_allclose(bridge.executed[0], 0.05)
    _, rewards, done, info = _run(env, _plan(0.05))
    assert done and info["success"] == 1 and rewards[-1] == 1.0
    lines = [json.loads(line) for line in (tmp_path / "chunks.jsonl").read_text().splitlines()]
    assert lines[0]["event"] == "reset" and lines[0]["gripper_effort"] == 2.0
    np.testing.assert_allclose(lines[0]["pose_reached"], np.array(lines[0]["pose_sent"]) + 0.001, atol=1e-4)
    assert [line.get("phase") for line in lines[1:]] == ["critical", "critical"]


def _auto_env(tmp_path, bridge, **overrides):
    return _critical_env(tmp_path, bridge, lift_m=0.03, **overrides)


def test_success_regrasps_lifts_and_carries_the_cover_without_a_manual_reset(tmp_path):
    bridge = FakeBridge(keys=["c", "s"])
    env = _auto_env(tmp_path, bridge)
    env.reset()
    _run(env, _plan(0.0))
    _, _, done, info = _run(env, _plan(0.0))
    assert done and info["end"] == "success"
    env.reset()
    assert bridge.calls[-3:-1] == ["regrasp", "reset"]
    # the fake executes with the gripper at 1.0 m, past RELEASE_M: release pose = joints of that first step
    np.testing.assert_allclose(bridge.regrasps[0]["pose"], [1, 1, 1, 1, 1, 1, POSE[6]])
    assert bridge.regrasps[0]["lift_m"] == 0.03 and bridge.regrasps[0]["ask"] is False
    assert bridge.reset_obs[-1]["keep_grip"] is True
    assert bridge.calls.count("reset") == 2  # the first reset and the carry; no manual reset


def test_release_pose_is_the_first_opening_not_the_end_pose(tmp_path):
    state = np.full(14, 0.5, dtype=np.float32)
    state[6] = 0.0265  # first chunk: the cover still held
    bridge = FakeBridge(keys=["c", "s"], exec_state=state)
    env = _auto_env(tmp_path, bridge)
    env.reset()
    _run(env, _plan(0.0))
    bridge.exec_state = np.full(14, 0.3, dtype=np.float32)
    bridge.exec_state[6] = 0.035  # second chunk: the gripper opens past 30 mm, the arm then rises (end pose differs)
    _run(env, _plan(0.0))
    env.reset()
    np.testing.assert_allclose(bridge.regrasps[0]["pose"][:6], 0.3)


def test_cover_never_released_uses_the_end_pose(tmp_path, monkeypatch):
    clock = [100.0]
    monkeypatch.setattr(env_mod.time, "monotonic", lambda: clock[0])
    state = np.zeros(14, dtype=np.float32)
    state[6] = 0.0265
    bridge = FakeBridge(exec_state=state)
    env = _auto_env(tmp_path, bridge, time_limit_s=5)
    env.reset()
    clock[0] = 105.0
    _run(env, _plan(0.0))
    env.reset()
    np.testing.assert_allclose(bridge.regrasps[0]["pose"][:6], [0, 1, 2, 3, 4, 5])  # end observation (fake observe)


def test_timeout_regrasps_and_asks_the_operator(tmp_path, monkeypatch):
    clock = [100.0]
    monkeypatch.setattr(env_mod.time, "monotonic", lambda: clock[0])
    bridge = FakeBridge()
    env = _auto_env(tmp_path, bridge, time_limit_s=5)
    env.reset()
    clock[0] = 105.0
    _, _, done, info = _run(env, _plan(0.0))
    assert done and info["end"] == "timeout"
    env.reset()
    assert bridge.regrasps[0]["ask"] is True
    assert bridge.calls[-3:-1] == ["regrasp", "reset"]


def test_operator_release_after_a_timeout_falls_back_to_manual(tmp_path, monkeypatch):
    clock = [100.0]
    monkeypatch.setattr(env_mod.time, "monotonic", lambda: clock[0])
    bridge = FakeBridge(regrasp_result={"held": True, "keep": False})
    env = _auto_env(tmp_path, bridge, time_limit_s=5)
    env.reset()
    clock[0] = 105.0
    _run(env, _plan(0.0))
    env.reset()
    assert bridge.calls[-3:-1] == ["regrasp", "reset"]
    assert "keep_grip" not in bridge.reset_obs[-1] and bridge.reset_obs[-1]["pose"] is not None


def test_cover_not_held_at_the_release_pose_falls_back_to_manual(tmp_path):
    bridge = FakeBridge(keys=["c", "s"], regrasp_result={"held": False, "keep": False})
    env = _auto_env(tmp_path, bridge)
    env.reset()
    _run(env, _plan(0.0))
    _run(env, _plan(0.0))
    env.reset()
    assert bridge.calls[-3:-1] == ["regrasp", "reset"] and "keep_grip" not in bridge.reset_obs[-1]


def test_failure_keeps_the_manual_reset(tmp_path):
    bridge = FakeBridge(keys=["c", "f"])
    env = _auto_env(tmp_path, bridge)
    env.reset()
    _run(env, _plan(0.0))
    _run(env, _plan(0.0))
    env.reset()
    assert "regrasp" not in bridge.calls and bridge.calls.count("reset") == 2


def test_lift_needs_the_critical_start(tmp_path):
    with pytest.raises(ValueError, match="lift_m"):
        _env(tmp_path, FakeBridge(), lift_m=0.03)


def test_critical_time_limit_counts_from_reset(tmp_path, monkeypatch):
    clock = [100.0]
    monkeypatch.setattr(env_mod.time, "monotonic", lambda: clock[0])
    env = _critical_env(tmp_path, FakeBridge(), time_limit_s=5)
    env.reset()
    clock[0] = 104.0
    assert not _run(env, _plan(0.0))[2]
    clock[0] = 105.0
    _, _, done, info = _run(env, _plan(0.0))
    assert done and info["end"] == "timeout"


def test_critical_jitter_within_bounds_and_gripper_fixed(tmp_path):
    bridge = FakeBridge()
    env = _critical_env(tmp_path, bridge)
    for _ in range(50):
        env.reset()
    poses = np.array(bridge.poses)
    offsets = poses - np.array(POSE, dtype=np.float32)
    assert np.all(np.abs(offsets[:, :6]) <= np.array(JITTER) + 1e-6)
    np.testing.assert_allclose(offsets[:, 6], 0.0, atol=1e-7)
    assert np.all(offsets[:, :5].std(axis=0) > 0.005)  # jitter is applied; joint 5 has jitter 0
    np.testing.assert_allclose(offsets[:, 5], 0.0, atol=1e-6)


def test_critical_eval_reset_id_repeats_the_pose(tmp_path):
    plan_file = tmp_path / "plan.jsonl"
    plan_file.write_text(
        '{"trial": 1, "reset_id": 4, "condition": "base"}\n'
        '{"trial": 2, "reset_id": 4, "condition": "rlt"}\n'
        '{"trial": 3, "reset_id": 5, "condition": "rlt"}\n'
    )
    bridge = FakeBridge()
    env = _critical_env(tmp_path, bridge, eval_plan=str(plan_file))
    for _ in range(3):
        env.reset()
    np.testing.assert_array_equal(bridge.poses[0], bridge.poses[1])
    assert not np.array_equal(bridge.poses[0], bridge.poses[2])
    other = FakeBridge()  # a new run with the same seed gets the same evaluation poses
    env = _critical_env(tmp_path, other, eval_plan=str(plan_file))
    env.reset()
    np.testing.assert_array_equal(other.poses[0], bridge.poses[0])


def test_critical_key_validation(tmp_path):
    with pytest.raises(ValueError, match="start must be"):
        _env(tmp_path, FakeBridge(), start="midway")
    for bad, match in (
        ({"critical_start_pose": None}, "critical_start_pose"),
        ({"critical_start_pose": POSE[:6]}, "critical_start_pose"),
        ({"critical_start_pose": [float("nan")] * 7}, "critical_start_pose"),
        ({"critical_start_jitter": JITTER + [0.0]}, "critical_start_jitter"),
        ({"critical_start_jitter": [-0.01] * 6}, "critical_start_jitter"),
        ({"seed": None}, "seed"),
        ({"seed": 1.5}, "seed"),
    ):
        with pytest.raises(ValueError, match=match):
            _critical_env(tmp_path, FakeBridge(), **bad)
    env = _env(tmp_path, FakeBridge(), start="handover", critical_start_pose=None, seed=None)  # ignored
    env.reset()


def test_video_per_episode_with_the_summary_on_the_last_chunk(tmp_path):
    bridge = FakeBridge(keys=["", "s"])
    env = _critical_env(tmp_path, bridge, chunk_log=str(tmp_path / "chunks.jsonl"), video_dir=str(tmp_path / "videos"))
    env.reset()
    assert len(bridge.videos) == 1 and bridge.videos[0].startswith(str((tmp_path / "videos" / "episode_000_").resolve()))
    _run(env, _plan(0.05))
    assert "video_stop" not in bridge.calls
    _run(env, _plan(0.05))
    assert bridge.calls.count("video_stop") == 1
    lines = [json.loads(line) for line in (tmp_path / "chunks.jsonl").read_text().splitlines()]
    assert lines[0]["video"] == bridge.videos[0]
    assert "video" not in lines[1] and lines[2]["video"]["cameras"]["cam_high"]["frames"] == 30


def test_no_video_without_video_dir(tmp_path):
    bridge = FakeBridge(keys=["s"])
    env = _critical_env(tmp_path, bridge)
    env.reset()
    _run(env, _plan(0.05))
    assert bridge.videos == [] and "video_stop" not in bridge.calls


def test_full_plan_saved_per_episode(tmp_path):
    bridge = FakeBridge(keys=["", "s"])
    env = _critical_env(tmp_path, bridge, chunk_log=str(tmp_path / "chunks.jsonl"), plan_dir=str(tmp_path / "plans"))
    env.reset()
    for k in range(2):
        plan = _plan(0.05)
        plan.full_ref_chunk = np.full((1, 50, 32), k, dtype=np.float32)  # server shape, padded action dim
        _run(env, plan)
    files = list((tmp_path / "plans").glob("episode_000_*.npz"))
    assert len(files) == 1
    plans = np.load(files[0])["plans"]
    assert plans.shape == (2, 50, 7) and plans[1].max() == 1
    last = json.loads((tmp_path / "chunks.jsonl").read_text().splitlines()[-1])
    assert last["plans"] == str(files[0])


def test_resumed_run_continues_the_episode_numbering(tmp_path):
    log = tmp_path / "chunks.jsonl"
    env = _critical_env(tmp_path, FakeBridge(keys=["s"]), chunk_log=str(log))
    env.reset()
    _run(env, _plan(0.05))
    env = _critical_env(tmp_path, FakeBridge(keys=["s"]), chunk_log=str(log), video_dir=str(tmp_path / "v"))
    env.reset()
    _run(env, _plan(0.05))
    assert [json.loads(line)["episode"] for line in log.read_text().splitlines()] == [0, 0, 1, 1]
    assert (tmp_path / "v").exists() is False  # the fake bridge writes no video; the name is checked below
    assert env._name.startswith("episode_001_")
