"""Trossen environment for the RLT Stage 2 loop: EXP-03 on the right follower arm, through the robot bridge.

The bridge (dual-arm-vla `scripts/inference/rlt_bridge.py`, project environment) owns the arm, the cameras, the
hardware lock and the keyboard. This class runs in the env_driver process (trossen-rlt environment), follows
`rlt_frames_env.FramesChunkEnv`, and talks to the bridge with openpi_client's websocket client.

Two episode starts (env.json `start`):
  handover  (default) the paper's data collection (Sec. V): the bridge resets the arm as between S4 trials
            (gripper open, home, Enter, S4 start pose); the VLA grasps and carries the cover; the operator presses
            c above the slot and the RL policy controls the critical phase from the next chunk. Chunks before c
            execute the VLA reference and are marked drop_transition, so the env driver stores only the critical
            phase.
  critical  the paper's critical-phase setting (Sec. VI-A, App. B): every reset puts the arm just before the
            critical phase, cover in the gripper, at critical_start_pose plus a uniform per-joint offset within
            +- critical_start_jitter (joints 0-5; the gripper goal is not jittered). The RL policy controls from
            the first chunk, every chunk is stored, the time limit counts from the reset, and c is ignored. The
            offsets come from a generator seeded with `seed`; during an eval_plan trial from (seed, reset_id),
            so an evaluation reset repeats exactly.
Per chunk:

  1. the chunk-start observation: both images resized to 224 x 224 with openpi's resize_with_pad (the server's
     own resize then leaves them unchanged), and 14 state values, 7 joint positions then 7 velocities;
  2. the planner: RLT server (z_rl, 10-step reference), then the actor;
  3. the actor chunk is clipped to the reference +- cap; above the abort limit the episode ends as a failure
     and the arm does not move;
  4. the bridge executes the chunk at 30 Hz and returns the actions actually sent; the step trace holds those;
  5. the episode ends on the operator's s (success, reward 1) or f, on a stall, or at the time limit (failure);
     s or f before c ends it with nothing stored.

Human takeover (bridge started with --takeover; the bridge's metadata says `takeover`): the operator takes over with
the right leader (space in the bridge terminal) and hands back the same way. Steps the operator drove are stored as
source HUMAN with human_controlled set; a chunk with both is MIXED (rlt_online_rl uses the executed action as the BC
target for those steps). While a takeover runs at the chunk start, the actor chunk is not executed, so the cap and the
abort limit are not applied to it. A leader fault during a takeover ends the episode as a failure ("leader fault").
At every episode end the env sends `hold`, which ends a takeover still running. The time limit keeps counting during
a takeover. Do not use takeover in evaluation runs (eval_plan): it would change the condition under test.

Settings: a JSON file named by $RLT_ENV_CONFIG (template: rlt_online_rl/configs/tasks/exp03/env.json):
  bridge        "host:port" of the bridge
  time_limit_s  time limit L of the critical phase, counted from the handover key c (critical start: from the reset)
  start         "handover" (default) or "critical"
  critical_start_pose    7 values: joints 0-5 (rad) and the gripper goal (m); required when start is "critical"
  critical_start_jitter  6 values (rad, >= 0); required when start is "critical"
  seed          integer; required when start is "critical"
  lift_m        optional, critical start: after a success or a timeout the bridge closes on the cover at its release
                pose (joints at the first step the gripper opened past RELEASE_M; the end pose if it never opened),
                lifts it straight up by lift_m (m), and carries it to the next start; a cover still held is lifted
                without opening; a timeout asks the operator to keep the grip. null (default): manual reset
  cap, abort    7 per-joint limits on |actor - reference| (rad; gripper m). null until Step 0 sets them; while
                null, a chunk from the actor is refused, so only the VLA may act
  eval_plan     optional JSONL file, one trial per line: {"trial", "reset_id", "condition": "rlt" or "base"};
                a base trial executes the reference chunk through the same code
  chunk_log     optional JSONL file, one line per chunk; with the critical start also one line per reset with the
                pose sent and the pose reached
  video_dir     optional folder: the bridge records both cameras per episode into
                <video_dir>/episode_<NNN>_<HHMMSS> (env episode counter, local start time); the video summary
                goes on the episode's last chunk_log line
  plan_dir      optional folder: the server's whole plan at every chunk start (all its steps, e.g. 50, not only
                the 10 executed), joints and gripper in absolute units, as <plan_dir>/<episode name>.npz with
                `plans` [chunks, steps, 7]; the episode name matches the video folder

    RLT_ENV_CONFIG=env.json uv run --project <fork> <fork>/rlt_online_rl/scripts/run_online_rl.py \
        --config config.yaml --env-factory rlt_trossen_env:TrossenChunkEnv   (with PYTHONPATH=<fork>/scripts)
"""

import json
import os
import pathlib
import time

import numpy as np
from openpi_client import image_tools
from openpi_client.websocket_client_policy import WebsocketClientPolicy
from rlt_online_rl.replay import TransitionSource

PROMPT = "insert the servo cover into the slot"
ACTION_DIM = 7
RELEASE_M = 0.030  # gripper width past which the cover counts as released (scripts/analysis/critical_phase_time.py)
IMAGE_SIZE = 224
SUCCESS_KEY, FAILURE_KEY, HANDOVER_KEY = "s", "f", "c"


def limit_chunk(actions: np.ndarray, refs: np.ndarray, cap: np.ndarray, abort: np.ndarray) -> tuple[np.ndarray, int, bool]:
    """Returns the chunk clipped to refs +- cap, the number of clipped values, and whether any value is above abort."""
    clipped = np.clip(actions, refs - cap, refs + cap)
    return clipped, int((clipped != actions).sum()), bool((np.abs(actions - refs) > abort).any())


def _joint_vector(value, name: str) -> np.ndarray | None:
    if value is None:
        return None
    vector = np.asarray(value, dtype=np.float32)
    if vector.shape != (ACTION_DIM,):
        raise ValueError(f"{name} must have {ACTION_DIM} values, got {vector.shape}")
    return vector


class TrossenChunkEnv:
    def __init__(self, config_path: str | None = None, *, port=None):
        cfg = json.loads(pathlib.Path(config_path or os.environ["RLT_ENV_CONFIG"]).read_text())
        self._time_limit = float(cfg["time_limit_s"])
        self._cap = _joint_vector(cfg.get("cap"), "cap")
        self._abort = _joint_vector(cfg.get("abort"), "abort")
        if (self._cap is None) != (self._abort is None):
            raise ValueError("set both cap and abort, or neither")
        if self._cap is not None and not np.all(self._abort > self._cap):
            raise ValueError("abort must be above cap for every joint")
        self._plan = None
        if cfg.get("eval_plan"):
            lines = pathlib.Path(cfg["eval_plan"]).read_text().splitlines()
            self._plan = [json.loads(line) for line in lines if line.strip()]
            if any(t["condition"] not in ("rlt", "base") for t in self._plan):
                raise ValueError("eval_plan conditions must be 'rlt' or 'base'")
        self._chunk_log = cfg.get("chunk_log")
        self._video_dir = cfg.get("video_dir")
        self._plan_dir = cfg.get("plan_dir")
        self._plans = []
        self._name = ""
        self._start_mode = cfg.get("start", "handover")
        if self._start_mode not in ("handover", "critical"):
            raise ValueError("start must be 'handover' or 'critical'")
        if self._start_mode == "critical":
            self._pose = _joint_vector(cfg.get("critical_start_pose"), "critical_start_pose")
            jitter = cfg.get("critical_start_jitter")
            self._jitter = None if jitter is None else np.asarray(jitter, dtype=np.float64)
            self._seed = cfg.get("seed")
            if self._pose is None or not np.all(np.isfinite(self._pose)):
                raise ValueError("critical start: critical_start_pose needs 7 finite values")
            if self._jitter is None or self._jitter.shape != (ACTION_DIM - 1,) or not np.all(self._jitter >= 0):
                raise ValueError("critical start: critical_start_jitter needs 6 values >= 0")
            if not isinstance(self._seed, int) or isinstance(self._seed, bool):
                raise ValueError("critical start: seed must be an integer")
            self._rng = np.random.default_rng(self._seed)
        self._lift = cfg.get("lift_m")
        if self._lift is not None and (self._start_mode != "critical" or not float(self._lift) > 0):
            raise ValueError("lift_m needs start 'critical' and a value above 0 (m), or null")
        self._after = None  # how the last critical episode ended, for the automated reset
        self._release = None  # joints 0-5 (rad) where the gripper first opened in this episode, else at its end
        if port is None:
            host, port_number = cfg["bridge"].rsplit(":", 1)
            port = WebsocketClientPolicy(host, int(port_number))
        self._port = port
        metadata = port.get_server_metadata() if hasattr(port, "get_server_metadata") else {}
        self._takeover = bool(metadata.get("takeover", False))
        self._human = False  # a takeover ran when the last observation was taken
        self._episode = -1
        if self._chunk_log and pathlib.Path(self._chunk_log).exists():
            # a resumed run continues the numbering (video and plan names, eval_plan position).
            # shortcut: an episode cut off by a crash keeps its number here but not in replay; fine while
            # resumes follow a clean stop, else map to the driver's episode_id.
            lines = pathlib.Path(self._chunk_log).read_text().splitlines()
            self._episode = max((json.loads(line)["episode"] for line in lines if line.strip()), default=-1)
        self._trial = None
        self._chunk = 0
        self._obs = None
        self._critical = False
        self._start = 0.0

    def _log(self, record: dict) -> None:
        if self._chunk_log:
            with open(self._chunk_log, "a") as f:
                f.write(json.dumps({"time": time.time(), "episode": self._episode, "trial": self._trial, **record}) + "\n")

    def critical_pose(self) -> np.ndarray:
        """critical_start_pose plus a uniform offset within +- jitter on joints 0-5; repeatable per eval reset_id."""
        rng = self._rng if self._trial is None else np.random.default_rng([self._seed, int(self._trial["reset_id"])])
        pose = self._pose.astype(np.float64)
        pose[: ACTION_DIM - 1] += rng.uniform(-self._jitter, self._jitter)
        return pose

    def _call(self, cmd: str, **kwargs) -> dict:
        return self._port.infer({"cmd": cmd, **kwargs})

    @staticmethod
    def _observation(state, images) -> dict:
        return {"state": np.asarray(state, dtype=np.float32), "images": images, "prompt": PROMPT}

    def _observe(self) -> dict:
        result = self._call("observe")
        images = {
            cam: np.ascontiguousarray(
                image_tools.resize_with_pad(np.asarray(img).transpose(1, 2, 0), IMAGE_SIZE, IMAGE_SIZE).transpose(2, 0, 1)
            )
            for cam, img in result["images"].items()
        }
        self._human = bool(result.get("human", False))
        return self._observation(result["state"], images)

    def _auto_reset(self, note: str, pose: np.ndarray, video: dict) -> dict | None:
        """Regrasp the cover at its release pose, lift it, carry it to the next start. None: manual reset needed."""
        release = np.concatenate([self._release, pose[6:7]]).astype(np.float32)
        lifted = self._call("regrasp", pose=release, lift_m=float(self._lift), ask=self._after == "timeout")
        self._log({"event": "regrasp", "after": self._after, "held": bool(lifted["held"]),
                   "keep": bool(lifted["keep"])})
        if not (lifted["held"] and lifted["keep"]):
            return None
        # shortcut: a cover lost during the carry leaves a short video in the same folder before the manual
        # reset records again; rare, not fixed. Upgrade: pass the video only once the carry has held.
        return self._call("reset", note=note, pose=pose.astype(np.float32), keep_grip=True, **video)

    def reset(self) -> dict:
        self._episode += 1
        self._chunk = 0
        self._trial = None
        if self._plan is not None:
            if self._episode >= len(self._plan):
                raise RuntimeError(f"evaluation plan finished after {len(self._plan)} trials")
            self._trial = self._plan[self._episode]
        note = (
            f"trial {self._trial['trial']}, reset {self._trial['reset_id']}"
            if self._trial is not None
            else f"episode {self._episode}"
        )
        # the time keeps a resumed run's names apart (the episode counter restarts at 0)
        self._name = f"episode_{self._episode:03d}_{time.strftime('%H%M%S')}"
        self._plans = []
        video = {}
        if self._video_dir:  # absolute: the bridge runs in another working directory
            video = {"video": str(pathlib.Path(self._video_dir).resolve() / self._name)}
        if self._start_mode == "critical":
            pose = self.critical_pose()
            result = None
            if self._lift is not None and self._after in ("success", "timeout") and self._release is not None:
                result = self._auto_reset(note, pose, video)
            if result is None or not result.get("held"):  # manual: the operator puts a cover in the gripper
                result = self._call("reset", note=note, pose=pose.astype(np.float32), **video)
            self._after, self._release = None, None
            self._critical = True
            self._start = time.monotonic()
            self._log(
                {
                    "event": "reset",
                    **video,
                    "pose_sent": pose.round(5).tolist(),
                    "pose_reached": np.asarray(result["pose"], dtype=np.float64).round(5).tolist(),
                    "gripper_effort": result.get("gripper_effort"),
                    "gripper_external_effort": result.get("gripper_external_effort"),
                }
            )
        else:
            self._call("reset", note=note, **video)
            self._critical = False
        self._obs = self._observe()
        return self._obs

    def execute_chunk(self, *, control_hz: float, policy_planner) -> tuple[dict, list[float], bool, dict]:
        start_obs = self._obs
        t0 = time.monotonic()
        plan = policy_planner(start_obs, 0)
        planner_s = time.monotonic() - t0

        proposed = np.asarray(plan.action_chunk, dtype=np.float32)[:, :ACTION_DIM]
        refs = np.asarray(plan.ref_chunk, dtype=np.float32)[:, :ACTION_DIM]
        if not (np.all(np.isfinite(proposed)) and np.all(np.isfinite(refs))):
            raise ValueError("planner returned non-finite actions")
        full = getattr(plan, "full_ref_chunk", None)
        if self._plan_dir and full is not None:
            full = np.asarray(full, dtype=np.float32)
            self._plans.append(full.reshape(-1, full.shape[-1])[:, :ACTION_DIM])
        critical = self._critical
        actions, source = proposed, int(plan.source)
        if not critical or (self._trial is not None and self._trial["condition"] == "base"):
            actions, source = refs, int(TransitionSource.BASE)

        clipped_values, aborted = 0, False
        human_start = self._human  # the bridge ignores the chunk's actions while a takeover runs
        if source != int(TransitionSource.BASE) and not human_start:
            if self._cap is None:
                raise RuntimeError("the actor proposed a chunk, but cap and abort are not set in the env config")
            actions, clipped_values, aborted = limit_chunk(actions, refs, self._cap, self._abort)

        n = actions.shape[0]
        if aborted:  # not executed: the arm keeps its last goal
            sent = actions
            states = np.repeat(start_obs["state"][None], n, axis=0)
            result = {"limit_clips": 0, "cap_clamps": 0, "stall": -1}
            human = np.zeros(n, dtype=bool)
            end_obs = start_obs
        else:
            result = self._call("execute", actions=actions, hz=float(control_hz))
            sent = np.asarray(result["sent"], dtype=np.float32)
            states = np.asarray(result["states"], dtype=np.float32)
            if len(sent) == 0:
                raise RuntimeError("bridge executed no step")
            human = np.asarray(result.get("human", np.zeros(len(sent))), dtype=bool)
            if len(sent) < n:
                human = np.concatenate([human, np.repeat(human[-1:], n - len(human))])
                # shortcut: a stall stops the chunk early; padding with the last goal and state keeps one full
                # replay window. The stall ends the episode, so no later step depends on it.
                sent = np.concatenate([sent, np.repeat(sent[-1:], n - len(sent), axis=0)])
                states = np.concatenate([states, np.repeat(states[-1:], n - len(states), axis=0)])
            end_obs = self._observe()
        key = self._call("label")["key"]

        stalled = int(result["stall"]) >= 0
        leader_fault = result.get("leader_fault")
        timed_out = critical and time.monotonic() - self._start >= self._time_limit
        if not critical and key == HANDOVER_KEY:  # never reached with the critical start
            self._critical = True
            self._start = time.monotonic()
        if aborted:
            end = "abort"
        elif key in (SUCCESS_KEY, FAILURE_KEY):
            end = ("success" if key == SUCCESS_KEY else "failure") if critical else "ended before handover"
        elif leader_fault:
            end = "leader fault"
        elif stalled:
            end = "stall"
        elif timed_out:
            end = "timeout"
        else:
            end = None
        done = end is not None
        if critical and self._release is None and not aborted:
            opened = np.where(states[:, ACTION_DIM - 1] > RELEASE_M)[0]
            if len(opened):
                self._release = states[opened[0], : ACTION_DIM - 1].astype(np.float64)
        if done and critical:
            self._after = end
            if self._release is None:
                self._release = np.asarray(end_obs["state"][: ACTION_DIM - 1], dtype=np.float64)
        success = int(end == "success")
        if done and self._takeover:
            self._call("hold")  # ends a takeover still running; the follower holds where the leader stopped
        video = {"video": self._call("video_stop")} if done and self._video_dir else {}
        if done and self._plans:
            path = pathlib.Path(self._plan_dir) / f"{self._name}.npz"
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez(path, plans=np.stack(self._plans))
            video["plans"] = str(path)

        # In-chunk steps keep the chunk-start images (one image pair per chunk crosses the socket and the replay
        # pickle stores it once); chunk-start replay (step_trace_stride 0) reads only chunk starts.
        observations = [start_obs, *(self._observation(states[k], start_obs["images"]) for k in range(n - 1)), end_obs]
        rewards = [0.0] * n
        rewards[-1] = float(success)
        step_sources = np.where(human, int(TransitionSource.HUMAN), source)
        if human.all():
            source = int(TransitionSource.HUMAN)
        elif human.any():
            source = int(TransitionSource.MIXED)
        step_trace = [
            {
                "observation": observations[k],
                "action": sent[k],
                "ref_action": refs[k],
                "reward": rewards[k],
                "next_observation": observations[k + 1],
                "human_controlled": bool(human[k]),
                "source": int(step_sources[k]),
                "actor_param_version": -1 if human[k] else int(plan.actor_param_version),
                "done": done and k == n - 1,
            }
            for k in range(n)
        ]

        self._log(
            {
                "chunk": self._chunk,
                "phase": "critical" if critical else "prefix",
                "planner_ms": planner_s * 1000,
                "source": source,
                "actor_param_version": int(plan.actor_param_version),
                "max_deviation": np.abs(proposed - refs).max(axis=0).round(5).tolist(),
                "cap_clipped_values": clipped_values,
                "limit_clips": int(result["limit_clips"]),
                "cap_clamps": int(result["cap_clamps"]),
                "stall_joint": int(result["stall"]),
                **({"human_steps": int(human.sum()), "leader_fault": leader_fault} if self._takeover else {}),
                "key": key,
                "end": end,
                **video,
            }
        )
        self._chunk += 1
        self._obs = end_obs
        return (
            end_obs,
            rewards,
            done,
            {
                "success": success,
                "end": end,
                "intervention_flag": bool(human.any()),
                "drop_transition": not critical,
                "source": source,
                "step_trace": step_trace,
                "policy_anchor_offsets": [],
                "policy_anchor_features": [],
                "chunk_start_features": plan.start_features,
            },
        )
