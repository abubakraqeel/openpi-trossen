"""RLT Stage 2 timing experiment (build step 1), fork side. No robot, no arm motion.

Subcommands (run from the fork root with the fork environment, through the PyAV wrapper for `frames`):

  frames   Cache --num EXP-03 frames (uint8 CHW images and the 7-dim state, as the robot client sends them)
           to an .npz, so the other measurements need neither the dataset nor a decoder.
  policy   In-process latency of policy.infer per observation: --mode shared (one prefix pass), two_pass
           (prefix twice, the simple path) or vla_only (openpi's normal policy, the S4 baseline).
           --with-learner runs `learner` in a second process on the same GPU during the measurement.
  actor    Latency of the 2 x 256 actor: ActorService.infer in-process, then over HTTP via ActorClient
           against the service in its own process. The actor is untrained (its timing does not depend on it).
  learner  Realistic learner load: LearnerService.train_once in a loop on random transitions of the EXP-03
           shapes, batch --batch-size, writing actor snapshots as in a real run.

Each command writes a JSON record (per-call milliseconds and a summary) to --out.
"""

import dataclasses
import json
import os
import pathlib
import platform
import signal
import subprocess
import sys
import tempfile
import time

import numpy as np
import tyro

PROMPT = "insert the servo cover into the slot"
CAMERAS = ("cam_high", "cam_right_wrist")


def _configure_xla(mem_fraction: float | None) -> None:
    # Must run before jax is imported.
    if mem_fraction is not None:
        os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"] = str(mem_fraction)
        os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"


def summarise(ms: list[float]) -> dict:
    a = np.asarray(ms, dtype=np.float64)
    return {
        "n": int(a.size),
        "mean_ms": float(a.mean()),
        "p50_ms": float(np.percentile(a, 50)),
        "p95_ms": float(np.percentile(a, 95)),
        "p99_ms": float(np.percentile(a, 99)),
        "max_ms": float(a.max()),
        "over_170_ms": int((a > 170).sum()),
        "over_300_ms": int((a > 300).sum()),
    }


def _environment() -> dict:
    import jax

    def git(*args):
        try:
            return subprocess.check_output(["git", *args], text=True, stderr=subprocess.DEVNULL).strip()
        except Exception:
            return None

    return {
        "host": platform.node(),
        "devices": [str(d) for d in jax.devices()],
        "fork_commit": git("rev-parse", "HEAD"),
        "fork_dirty": bool(git("status", "--porcelain", "--untracked-files=no")),
        "xla_mem_fraction": os.environ.get("XLA_PYTHON_CLIENT_MEM_FRACTION"),
        "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }


def _memory() -> dict:
    import jax

    stats = jax.devices()[0].memory_stats() or {}
    return {k: stats.get(k) for k in ("bytes_in_use", "peak_bytes_in_use", "bytes_limit")}


def _write(out: str, record: dict) -> None:
    path = pathlib.Path(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2))
    print(json.dumps(record.get("summary", {}), indent=2))
    print(f"wrote {path}")


def load_frames(path: str) -> list[dict]:
    data = np.load(path)
    return [
        {"images": {cam: data[cam][i] for cam in CAMERAS}, "state": data["state"][i], "prompt": PROMPT}
        for i in range(data["state"].shape[0])
    ]


@dataclasses.dataclass
class Frames:
    out: str
    config: str = "pi05_exp03"
    num: int = 100
    seed: int = 0


def cmd_frames(args: Frames) -> None:
    from openpi.training import config as _config
    from openpi.training import data_loader as _data_loader

    cfg = _config.get_config(args.config)
    data_config = cfg.data.create(cfg.assets_dirs, cfg.model)
    dataset = _data_loader.create_torch_dataset(data_config, cfg.model.action_horizon, cfg.model)
    idx = np.sort(np.random.default_rng(args.seed).choice(len(dataset), args.num, replace=False))
    arrays = {cam: [] for cam in CAMERAS}
    arrays["state"], arrays["index"] = [], []
    for i in idx:
        item = dataset[int(i)]
        for cam in CAMERAS:
            img = np.asarray(item[f"observation.images.{cam}"], dtype=np.float32)  # CHW in [0, 1]
            arrays[cam].append(np.clip(np.round(img * 255), 0, 255).astype(np.uint8))
        arrays["state"].append(np.asarray(item["observation.state"], dtype=np.float32))
        arrays["index"].append(int(i))
    pathlib.Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, **{k: np.stack(v) for k, v in arrays.items()})
    print(f"wrote {len(idx)} frames ({arrays['cam_high'][0].shape} per camera) to {args.out}")


@dataclasses.dataclass
class Policy:
    checkpoint_dir: str
    frames: str
    out: str
    mode: str = "shared"  # shared | two_pass | vla_only
    config: str = "rlt_pi05_exp03"  # vla_only uses pi05_exp03
    allow_random_rlt: bool = False
    n: int = 500
    warmup: int = 10
    mem_fraction: float | None = None
    with_learner: bool = False
    learner_mem_fraction: float = 0.15
    learner_batch_size: int = 128


def _start_learner(args: Policy, log_dir: pathlib.Path) -> subprocess.Popen:
    log_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        __file__,
        "learner",
        "--out",
        str(log_dir / "learner.json"),
        "--seconds",
        "100000",
        "--batch-size",
        str(args.learner_batch_size),
        "--mem-fraction",
        str(args.learner_mem_fraction),
        "--ready-file",
        str(log_dir / "learner.ready"),
    ]
    with open(log_dir / "learner.log", "w") as log:  # the child keeps its own handle
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
    while not (log_dir / "learner.ready").exists():
        if proc.poll() is not None:
            raise RuntimeError(f"learner exited early; see {log_dir / 'learner.log'}")
        time.sleep(1)
    return proc


def cmd_policy(args: Policy) -> None:
    _configure_xla(args.mem_fraction)
    from openpi.policies import policy_config
    from openpi.policies import rlt_policy
    from openpi.training import config as _config

    frames = load_frames(args.frames)
    t0 = time.monotonic()
    if args.mode == "vla_only":
        policy = policy_config.create_trained_policy(_config.get_config("pi05_exp03"), args.checkpoint_dir)
    elif args.mode in ("shared", "two_pass"):
        policy = rlt_policy.create_rlt_policy(
            _config.get_config(args.config),
            args.checkpoint_dir,
            shared_prefix=args.mode == "shared",
            allow_random_rlt=args.allow_random_rlt,
        )
    else:
        raise ValueError(f"unknown mode {args.mode}")
    load_s = time.monotonic() - t0

    for i in range(args.warmup):  # includes JIT compilation
        policy.infer(frames[i % len(frames)])

    learner = None
    if args.with_learner:
        learner = _start_learner(args, pathlib.Path(args.out).with_suffix("") / "learner")
    try:
        ms = []
        for i in range(args.n):
            start = time.monotonic()
            result = policy.infer(frames[i % len(frames)])
            ms.append((time.monotonic() - start) * 1000)
        assert np.all(np.isfinite(result["actions" if args.mode == "vla_only" else "ref_chunk"]))
    finally:
        if learner is not None:
            learner.terminate()
            learner.wait(timeout=30)

    _write(
        args.out,
        {
            "command": "policy",
            "args": dataclasses.asdict(args),
            "environment": _environment(),
            "load_s": load_s,
            "memory": _memory(),
            "rl_token_trained": getattr(policy, "metadata", {}).get("rl_token_trained"),
            "summary": summarise(ms),
            "ms": ms,
        },
    )


def _rl_config():
    from rlt_online_rl.config import RLTOnlineRLConfig

    # EXP-03 shapes; the remaining settings are the package defaults (2 x 256 MLPs).
    return RLTOnlineRLConfig(action_dim=7, chunk_len=10, z_dim=2048, proprio_dim=7, warmup_min_size=1)


class _RandomReplay:
    """Replay stand-in: a pool of random transitions with the EXP-03 shapes; unlimited update budget."""

    def __init__(self, cfg, pool: int = 4096, seed: int = 0):
        rng = np.random.default_rng(seed)
        f32 = lambda *s: rng.standard_normal((pool, *s)).astype(np.float32)  # noqa: E731
        self._pool = {
            "z_rl": f32(cfg.z_dim),
            "proprio": f32(cfg.proprio_dim),
            "ref_chunk": f32(cfg.chunk_len, cfg.action_dim),
            "action_chunk": f32(cfg.chunk_len, cfg.action_dim),
            "rewards": np.zeros((pool, cfg.chunk_len), np.float32),
            "done": (rng.random(pool) < 0.02).astype(np.float32),
            "next_z_rl": f32(cfg.z_dim),
            "next_proprio": f32(cfg.proprio_dim),
            "next_ref_chunk": f32(cfg.chunk_len, cfg.action_dim),
            "source": np.zeros(pool, np.uint8),
            "source_chunk": np.zeros((pool, cfg.chunk_len), np.uint8),
            "success": np.zeros(pool, np.int8),
            "intervention_flag": np.zeros(pool, np.bool_),
            "episode_id": np.zeros(pool, np.int32),
            "step_id": np.arange(pool, dtype=np.int32),
        }
        self._rng = rng
        self._n = pool

    def sample_batch(self, batch_size: int) -> dict:
        idx = self._rng.integers(0, self._n, batch_size)
        return {k: v[idx] for k, v in self._pool.items()}

    def stats(self) -> dict:
        return {"size": self._n, "adds_total": 10**9}


def _learner(cfg, workdir: pathlib.Path, batch_size: int):
    from rlt_online_rl.config import LearnerServiceConfig
    from rlt_online_rl.trainer import LearnerService

    service_config = LearnerServiceConfig(
        sample_batch_size=batch_size,
        push_actor_interval_steps=500,
        checkpoint_interval_steps=10**9,
        checkpoint_dir=str(workdir / "checkpoints"),
        actor_snapshot_path=str(workdir / "actor_snapshot.pkl"),
    )
    return LearnerService(cfg, service_config, _RandomReplay(cfg))


@dataclasses.dataclass
class Learner:
    out: str
    seconds: float = 60.0
    batch_size: int = 128
    mem_fraction: float | None = 0.15
    ready_file: str | None = None


def cmd_learner(args: Learner) -> None:
    _configure_xla(args.mem_fraction)
    import logging

    logging.getLogger("rlt_online_rl").setLevel(logging.WARNING)

    def _stop(*_):  # `policy --with-learner` stops this process with SIGTERM; still write the record
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, _stop)
    cfg = _rl_config()
    with tempfile.TemporaryDirectory() as tmp:
        learner = _learner(cfg, pathlib.Path(tmp), args.batch_size)
        for _ in range(20):  # compile
            learner.train_once()
        if args.ready_file:
            pathlib.Path(args.ready_file).touch()
        steps, window = [], []
        end = time.monotonic() + args.seconds
        t_window = time.monotonic()
        try:
            while time.monotonic() < end:
                start = time.monotonic()
                learner.train_once()
                window.append((time.monotonic() - start) * 1000)
                if time.monotonic() - t_window >= 5.0:
                    steps.extend(window)
                    print(f"learner: {len(window) / (time.monotonic() - t_window):.0f} updates/s", flush=True)
                    window, t_window = [], time.monotonic()
        except KeyboardInterrupt:
            pass
        finally:
            steps.extend(window)
            _write(
                args.out,
                {
                    "command": "learner",
                    "args": dataclasses.asdict(args),
                    "environment": _environment(),
                    "memory": _memory(),
                    "summary": summarise(steps) if steps else {},
                    "updates_per_s": len(steps) / (sum(steps) / 1000) if steps else None,
                },
            )


@dataclasses.dataclass
class Actor:
    out: str
    n: int = 2000
    port: int = 9111
    mem_fraction: float | None = 0.05


def _serve_actor(snapshot: str, port: int) -> None:
    from rlt_online_rl.config import ActorServiceConfig
    from rlt_online_rl.inference import ActorService

    service = ActorService(_rl_config(), ActorServiceConfig(port=port, snapshot_path=snapshot))
    service.serve_forever()


def _actor_requests(cfg, n: int):
    from rlt_online_rl.inference import ActorRequest

    rng = np.random.default_rng(0)
    for i in range(n):
        yield ActorRequest(
            z_rl=rng.standard_normal(cfg.z_dim).astype(np.float32),
            proprio=rng.standard_normal(cfg.proprio_dim).astype(np.float32),
            ref_chunk=rng.standard_normal((cfg.chunk_len, cfg.action_dim)).astype(np.float32),
            request_id=str(i),
            episode_id=0,
            step_id=i,
            deterministic=False,
        )


def _wait_for_actor(service_or_client, timeout: float = 120.0) -> None:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        try:
            version = (
                service_or_client.actor_param_version
                if hasattr(service_or_client, "actor_param_version")
                else service_or_client.get_actor_param_version()
            )
            if version >= 0:
                return
        except Exception:
            pass
        time.sleep(0.5)
    raise TimeoutError("actor service did not load a snapshot")


def cmd_actor(args: Actor) -> None:
    _configure_xla(args.mem_fraction)
    import multiprocessing as mp

    from rlt_online_rl.config import ActorServiceConfig
    from rlt_online_rl.inference import ActorClient
    from rlt_online_rl.inference import ActorService
    from rlt_online_rl.replay import TransitionSource

    cfg = _rl_config()
    with tempfile.TemporaryDirectory() as tmp:
        _learner(cfg, pathlib.Path(tmp), 8)  # writes an untrained actor snapshot (version 0)
        snapshot = str(pathlib.Path(tmp) / "actor_snapshot.pkl")

        service = ActorService(cfg, ActorServiceConfig(snapshot_path=snapshot))
        _wait_for_actor(service)
        inproc = []
        for i, request in enumerate(_actor_requests(cfg, args.n + 20)):
            start = time.monotonic()
            response = service.infer(request)
            if i >= 20:
                inproc.append((time.monotonic() - start) * 1000)
        assert response.source == int(TransitionSource.RL), "actor fell back to the reference chunk"

        ctx = mp.get_context("spawn")
        proc = ctx.Process(target=_serve_actor, args=(snapshot, args.port), daemon=True)
        proc.start()
        try:
            client = ActorClient(f"http://127.0.0.1:{args.port}", timeout_sec=5.0)
            _wait_for_actor(client)
            http = []
            for i, request in enumerate(_actor_requests(cfg, args.n + 20)):
                start = time.monotonic()
                response = client.infer(request)
                if i >= 20:
                    http.append((time.monotonic() - start) * 1000)
            assert response.source == int(TransitionSource.RL)
        finally:
            proc.terminate()
            proc.join(timeout=10)

    _write(
        args.out,
        {
            "command": "actor",
            "args": dataclasses.asdict(args),
            "environment": _environment(),
            "summary": {"in_process": summarise(inproc), "http": summarise(http)},
            "ms_in_process": inproc,
            "ms_http": http,
        },
    )


def main() -> None:
    cmd = tyro.extras.subcommand_cli_from_dict({"frames": Frames, "policy": Policy, "actor": Actor, "learner": Learner})
    {Frames: cmd_frames, Policy: cmd_policy, Actor: cmd_actor, Learner: cmd_learner}[type(cmd)](cmd)


if __name__ == "__main__":
    main()
