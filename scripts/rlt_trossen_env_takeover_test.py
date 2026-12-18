"""Simulated checks of human takeover in the Trossen env: per-step HUMAN / MIXED sources, no cap or abort on a
chunk the operator drives, the leader-fault end, and `hold` at every episode end. No bridge or arm is used."""
import types

import numpy as np
from rlt_online_rl.replay import TransitionSource

from .rlt_trossen_env_test import FakeBridge, _env, _plan, _run


class TakeoverBridge(FakeBridge):
    """FakeBridge with the takeover capability: `human` per executed chunk (list of 10 flags), `observe_human` per
    observation, and an optional leader fault on one execute."""

    def __init__(self, human=(), observe_human=(), fault_on=None, **kwargs):
        super().__init__(**kwargs)
        self.human = list(human)
        self.observe_human = list(observe_human)
        self.fault_on = fault_on

    def get_server_metadata(self):
        return {"bridge": "rlt", "takeover": True}

    def infer(self, obs):
        if obs["cmd"] == "hold":
            self.calls.append("hold")
            return {"held": True}
        result = super().infer(obs)
        if obs["cmd"] == "observe":
            result["human"] = self.observe_human.pop(0) if self.observe_human else False
        if obs["cmd"] == "execute":
            flags = self.human.pop(0) if self.human else [False] * len(result["sent"])
            result["human"] = np.asarray(flags[: len(result["sent"])], dtype=bool)
            result["leader_fault"] = "leader lost" if len(self.executed) == self.fault_on else None
        return result


def _critical_env(tmp_path, bridge):
    env = _env(tmp_path, bridge, start="critical", critical_start_pose=[0.1] * 7,
               critical_start_jitter=[0.0] * 6, seed=0, chunk_log=str(tmp_path / "chunks.jsonl"))
    env.reset()
    return env


def test_mixed_chunk_marks_each_step(tmp_path):
    bridge = TakeoverBridge(human=[[False] * 4 + [True] * 6])
    env = _critical_env(tmp_path, bridge)
    _, _, done, info = _run(env, _plan(0.05))
    assert not done
    trace = info["step_trace"]
    assert [s["human_controlled"] for s in trace] == [False] * 4 + [True] * 6
    assert [s["source"] for s in trace] == [int(TransitionSource.RL)] * 4 + [int(TransitionSource.HUMAN)] * 6
    assert [s["actor_param_version"] for s in trace] == [3] * 4 + [-1] * 6
    assert info["source"] == int(TransitionSource.MIXED) and info["intervention_flag"]


def test_takeover_at_chunk_start_skips_cap_and_abort(tmp_path):
    # the actor proposes 0.5 rad off the reference (above abort 0.3), but the operator drives this chunk
    bridge = TakeoverBridge(observe_human=[True], human=[[True] * 10])
    env = _critical_env(tmp_path, bridge)
    _, _, done, info = _run(env, _plan(0.5))
    assert not done and info["end"] is None
    assert np.allclose(bridge.executed[-1], 0.5)  # passed unclipped; the bridge ignores it during a takeover
    assert info["source"] == int(TransitionSource.HUMAN)
    assert all(s["source"] == int(TransitionSource.HUMAN) for s in info["step_trace"])


def test_policy_chunk_after_hand_back_is_capped_again(tmp_path):
    bridge = TakeoverBridge(observe_human=[False])
    env = _critical_env(tmp_path, bridge)
    _, _, done, info = _run(env, _plan(0.5))
    assert done and info["end"] == "abort" and not bridge.executed


def test_leader_fault_ends_the_episode_and_holds(tmp_path):
    bridge = TakeoverBridge(human=[[False] * 2 + [True] * 8], fault_on=1, stall_after=5)
    env = _critical_env(tmp_path, bridge)
    _, rewards, done, info = _run(env, _plan(0.05))
    assert done and info["end"] == "leader fault" and rewards[-1] == 0.0
    assert len(info["step_trace"]) == 10 and info["step_trace"][-1]["human_controlled"]  # padded as the last step
    assert "hold" in bridge.calls


def test_every_episode_end_sends_hold(tmp_path):
    bridge = TakeoverBridge(keys=["s"])
    env = _critical_env(tmp_path, bridge)
    _, rewards, done, info = _run(env, _plan(0.05))
    assert done and info["end"] == "success" and rewards[-1] == 1.0
    assert bridge.calls.count("hold") == 1 and not info["intervention_flag"]


def test_bridge_without_takeover_gets_no_hold(tmp_path):
    bridge = FakeBridge(keys=["s"])
    env = _critical_env(tmp_path, bridge)
    _, _, done, info = _run(env, _plan(0.05))
    assert done and "hold" not in bridge.calls
    assert all(not s["human_controlled"] for s in info["step_trace"])


def test_driver_stores_mixed_and_human_transitions(tmp_path):
    """One episode through rlt_online_rl's EnvDriver: policy chunk, mixed chunk, human chunk, then s."""
    from rlt_online_rl.config import EnvDriverConfig, RLTOnlineRLConfig
    from rlt_online_rl.inference import EnvDriver

    cfg = RLTOnlineRLConfig(action_dim=7, chunk_len=10, z_dim=4, proprio_dim=14, actor_hidden_dim=8, actor_num_layers=1)
    bridge = TakeoverBridge(keys=["", "", "s"], human=[[False] * 10, [False] * 3 + [True] * 7, [True] * 10],
                            observe_human=[False, False, True, True])
    env = _critical_env(tmp_path, bridge)
    env.reset = lambda: env._obs  # the driver resets first; _critical_env already did

    class Features:
        def get_features(self, observation):
            return {"z_rl": np.zeros(4, np.float32), "ref_chunk": np.zeros((10, 7), np.float32),
                    "proprio": np.asarray(observation["state"], np.float32)}

    class Actor:
        def infer(self, request):
            return types.SimpleNamespace(refined_chunk=request.ref_chunk + 0.01, source=int(TransitionSource.RL),
                                         actor_param_version=5)

    class Replay:
        transitions = []

        def stats(self):
            return {"max_episode_id": -1, "journal_path": str(tmp_path / "replay" / "journal.pkl")}

        def add_transitions(self, transitions):
            self.transitions += transitions

    replay = Replay()
    driver = EnvDriver(env=env, feature_provider=Features(), actor_client=Actor(), replay_client=replay,
                       rl_config=cfg, env_config=EnvDriverConfig(control_frequency_hz=30.0, chunk_exec_horizon=10))
    summary = driver.run_episode(0)
    sources = [int(t.source) for t in replay.transitions]
    assert sources[:3] == [int(TransitionSource.RL), int(TransitionSource.MIXED), int(TransitionSource.HUMAN)]
    mixed = replay.transitions[1]
    assert mixed.source_chunk.tolist() == [int(TransitionSource.RL)] * 3 + [int(TransitionSource.HUMAN)] * 7
    assert mixed.intervention_flag and not replay.transitions[0].intervention_flag
    assert summary["human_steps"] == 17 and summary["rl_steps"] == 13 and summary["success"] == 1
