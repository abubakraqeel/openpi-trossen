"""Frames environment: a stand-in robot for the RLT Stage 2 loop (build step 1). No robot, no motion.

Replays recorded EXP-03 frames (camera images and joint state, from an .npz written by
`scripts/rlt_timing.py frames`, path in $RLT_FRAMES) as observations. Actions are checked and discarded.
It implements the chunk interface rlt_online_rl's EnvDriver uses for a real robot, `execute_chunk`, in the
same way as openpi-RLT's Pika adapter (train_deploy_alignment/pika_sync_ros.py), which TrossenEnv will
also follow:

  - at the start of each chunk, call policy_planner(observation, 0) once (VLA server, then actor), synchronously;
  - run the planned actions at control_hz;
  - return the per-step trace that replay is built from, with reward 1 on the last step of a successful episode.

Each episode lasts $RLT_FRAMES_EPISODE_CHUNKS chunks (default 9: 90 steps, 3 s at 30 Hz); every other
episode is labelled a success, so the learner sees both outcomes. If $RLT_FRAMES_TIMING_LOG is set, each
chunk appends one JSON line with the planner latency (the time a robot would hold still waiting for it).

    RLT_FRAMES=../../outputs/rlt_timing/frames.npz PYTHONPATH=scripts uv run --no-sync \
        rlt_online_rl/scripts/run_online_rl.py --config rlt_online_rl/configs/tasks/exp03_frames_check/online_rl.yaml \
        --env-factory rlt_frames_env:FramesChunkEnv --num-episodes 6
"""

import json
import os
import time

import numpy as np

PROMPT = "insert the servo cover into the slot"
CAMERAS = ("cam_high", "cam_right_wrist")
ACTION_DIM = 7


class FramesChunkEnv:
    def __init__(self, path: str | None = None, *, episode_chunks: int | None = None):
        data = np.load(path or os.environ["RLT_FRAMES"])
        self._images = {cam: data[cam] for cam in CAMERAS}
        self._state = data["state"]
        self._n = self._state.shape[0]
        self._episode_chunks = episode_chunks or int(os.environ.get("RLT_FRAMES_EPISODE_CHUNKS", "9"))
        self._timing_log = os.environ.get("RLT_FRAMES_TIMING_LOG")
        self._episode = -1
        self._chunk = 0
        self._cursor = 0

    def _observation(self) -> dict:
        i = self._cursor % self._n
        return {
            "images": {cam: self._images[cam][i] for cam in CAMERAS},
            "state": self._state[i].copy(),
            "prompt": PROMPT,
        }

    def reset(self) -> dict:
        self._episode += 1
        self._chunk = 0
        return self._observation()

    def execute_chunk(self, *, control_hz: float, policy_planner) -> tuple[dict, list[float], bool, dict]:
        period = 1.0 / control_hz
        observations = [self._observation()]

        start = time.monotonic()
        plan = policy_planner(observations[0], 0)  # the arm would hold its last command meanwhile
        planner_s = time.monotonic() - start

        actions = np.asarray(plan.action_chunk, dtype=np.float32)[:, :ACTION_DIM]
        refs = np.asarray(plan.ref_chunk, dtype=np.float32)[:, :ACTION_DIM]
        if not np.all(np.isfinite(actions)):
            raise ValueError("planner returned non-finite actions")

        next_tick = time.monotonic()
        for _ in range(actions.shape[0]):
            next_tick += period
            delay = next_tick - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            self._cursor += 1
            observations.append(self._observation())

        self._chunk += 1
        done = self._chunk >= self._episode_chunks
        success = int(done and self._episode % 2 == 0)
        rewards = [0.0] * actions.shape[0]
        if success:
            rewards[-1] = 1.0

        step_trace = [
            {
                "observation": observations[k],
                "action": actions[k],
                "ref_action": refs[k],
                "reward": rewards[k],
                "next_observation": observations[k + 1],
                "human_controlled": False,
                "source": int(plan.source),
                "actor_param_version": int(plan.actor_param_version),
                "done": done and k == actions.shape[0] - 1,
            }
            for k in range(actions.shape[0])
        ]

        if self._timing_log:
            with open(self._timing_log, "a") as f:
                f.write(
                    json.dumps(
                        {
                            "time": time.time(),
                            "episode": self._episode,
                            "chunk": self._chunk - 1,
                            "planner_ms": planner_s * 1000,
                            "source": int(plan.source),
                            "actor_param_version": int(plan.actor_param_version),
                        }
                    )
                    + "\n"
                )

        return (
            observations[-1],
            rewards,
            done,
            {
                "success": success,
                "intervention_flag": False,
                "source": int(plan.source),
                "step_trace": step_trace,
                "policy_anchor_offsets": [],
                "policy_anchor_features": [],
                "chunk_start_features": plan.start_features,
            },
        )
