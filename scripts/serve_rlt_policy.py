# Serve the RLT Stage 2 policy (frozen VLA + RL-token encoder) over openpi's websocket server.
# Ported from openpi-RLT (https://github.com/Yyshadow/openpi-RLT), commit c1e40ac, scripts/serve_rlt_policy.py.
# Licensed under Apache 2.0. The model and policy code is in src/openpi/policies/rlt_policy.py.
#
#   uv run scripts/serve_rlt_policy.py --config rlt_pi05_exp03 \
#       --checkpoint-dir checkpoints/rlt_pi05_exp03/rlt_exp03_v1/4999 --port 8000
#
# Each reply holds z_rl [z_dim], ref_chunk [action_horizon, action_dim] in absolute joint units, proprio (the
# raw input state) and policy_timing; a {"batch": [...]} request returns {"batch_results": [...]}.

import dataclasses
import logging
import socket

import numpy as np
import tyro

from openpi.policies import rlt_policy
from openpi.serving import websocket_policy_server
import openpi.training.config as _config


@dataclasses.dataclass
class Args:
    config: str = "rlt_pi05_exp03"
    # Stage 1 checkpoint step directory (params/{vla, rlt_module} and assets/).
    checkpoint_dir: str = ""
    port: int = 8000
    default_prompt: str | None = None
    # One prefix pass for both z_rl and the action chunk (False: two passes, the simple reference path).
    shared_prefix: bool = True
    # Timing only: accept a plain VLA checkpoint and keep a random encoder.
    allow_random_rlt: bool = False
    action_dim: int = 7
    # Batch sizes compiled at start-up; batch requests are padded up to one of them.
    compiled_batch_sizes: tuple[int, ...] = (1, 16)


def main(args: Args) -> None:
    logging.basicConfig(level=logging.INFO, force=True)
    if not args.checkpoint_dir:
        raise ValueError("--checkpoint-dir is required.")
    config = _config.get_config(args.config)
    policy = rlt_policy.create_rlt_policy(
        config,
        args.checkpoint_dir,
        shared_prefix=args.shared_prefix,
        allow_random_rlt=args.allow_random_rlt,
        action_dim=args.action_dim,
        compiled_batch_sizes=args.compiled_batch_sizes,
        default_prompt=args.default_prompt,
    )

    # Compile every batch size before serving so the first requests are not slow.
    obs = {
        "images": {"cam_high": np.zeros((3, 224, 224), np.uint8)},
        "state": np.zeros(args.action_dim, np.float32),
    }
    for size in args.compiled_batch_sizes:
        result = policy.infer({"batch": [obs] * size})
        logging.info("Warm-up batch %d: %.1f ms", size, result["total_infer_ms"])
    result = policy.infer(obs)
    logging.info("Single: z_rl %s, ref_chunk %s", result["z_rl"].shape, result["ref_chunk"].shape)

    hostname = socket.gethostname()
    logging.info("Serving RLT policy on %s port %d (shared_prefix=%s)", hostname, args.port, args.shared_prefix)
    websocket_policy_server.WebsocketPolicyServer(
        policy=policy, host="0.0.0.0", port=args.port, metadata=policy.metadata
    ).serve_forever()


if __name__ == "__main__":
    main(tyro.cli(Args))
