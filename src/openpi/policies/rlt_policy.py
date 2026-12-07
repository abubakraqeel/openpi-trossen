# RL token (RLT) Stage 2 policy: the frozen VLA returns its reference action chunk and the RL token z_rl.
# Ported from openpi-RLT (https://github.com/Yyshadow/openpi-RLT), commit c1e40ac, scripts/serve_rlt_policy.py.
# Licensed under Apache 2.0. Changes:
# - the image-token mask goes to the encoder (openpi-RLT passed None, so padded camera slots were encoded,
#   unlike in our Stage 1 training);
# - "proprio" is the raw input state, not the normalised one (rlt_online_rl takes proprio from the robot anyway);
# - the VLA gets only the first action_dim state values (joint positions); the rest (joint velocities) reach
#   "proprio" only, so the actor can use position and velocity (paper, Appendix B);
# - loads a Stage 1 checkpoint (params/{vla, rlt_module}) or, for timing only, a plain VLA checkpoint with a
#   randomly initialised encoder; the encoder stays float32 as in training, the VLA is bfloat16;
# - the library is separate from the server script so timing code can call it in-process.

from collections.abc import Sequence
import logging
import pathlib
import time
from typing import Any

import flax.nnx as nnx
import flax.nnx.bridge as nnx_bridge
import flax.traverse_util as traverse_util
import jax
import jax.numpy as jnp
import numpy as np
from openpi_client import base_policy as _base_policy
from typing_extensions import override

import openpi.models.model as _model
from openpi.models.rl_token import RLTokenConfig
from openpi.models.rl_token import RLTokenModel
import openpi.shared.array_typing as at
import openpi.shared.nnx_utils as nnx_utils
import openpi.training.checkpoints as _checkpoints
import openpi.training.config as _config
import openpi.transforms as _transforms


def create_rlt_config(config: _config.TrainConfig) -> RLTokenConfig:
    if config.rlt_num_tokens is None:
        raise ValueError(f"Config {config.name} has no RLT fields set.")
    kwargs = {}
    if config.rlt_num_tokens is not None:
        kwargs["num_rl_tokens"] = config.rlt_num_tokens
    if config.rlt_num_layers is not None:
        kwargs["num_layers"] = config.rlt_num_layers
    if config.rlt_embed_dim is not None:
        kwargs["embed_dim"] = config.rlt_embed_dim
    if config.rlt_input_dim is not None:
        kwargs["input_dim"] = config.rlt_input_dim
    return RLTokenConfig(**kwargs)


def infer_prefix_seq_len(model_config: _model.BaseModelConfig) -> int:
    def _get_len(rng):
        model = model_config.create(rng)
        obs = model_config.fake_obs(batch_size=1)
        embs, _ = model.extract_prefix_embeddings(rng, obs, image_only=True)
        return embs

    return jax.eval_shape(_get_len, jax.random.key(0)).shape[1]


class RLTInferenceModel(nnx.Module):
    """Frozen VLA plus RL-token encoder. `infer` returns (action chunk, z_rl)."""

    def __init__(
        self,
        vla_model: _model.BaseModel,
        rlt_config: RLTokenConfig,
        rngs: nnx.Rngs,
        prefix_seq_len: int,
        *,
        shared_prefix: bool = True,
    ):
        self.vla = vla_model
        self.shared_prefix = shared_prefix
        self.rlt_module = nnx_bridge.ToNNX(RLTokenModel(config=rlt_config))
        dummy_prefix = jnp.zeros((1, prefix_seq_len, rlt_config.input_dim))
        dummy_mask = jnp.ones((1, prefix_seq_len), dtype=jnp.bool_)
        self.rlt_module.lazy_init(dummy_prefix, dummy_mask, rngs=rngs)
        self.deterministic = True

    def infer(
        self,
        rng: at.KeyArrayLike,
        observation: _model.Observation,
        noise: at.Float[at.Array, "b ah ad"] | None = None,
    ) -> tuple[jnp.ndarray, jnp.ndarray]:
        """Returns actions [b, action_horizon, action_dim] and z_rl [b, num_rl_tokens, embed_dim]."""
        if self.shared_prefix:
            # One prefix pass: its image embeddings feed the encoder, its KV cache feeds action sampling.
            cache = self.vla.prepare_prefix_for_inference(observation)
            z_rl = self._encode(cache.image_prefix_out, cache.image_prefix_mask)
            actions = self.vla.sample_actions_from_prefix_cache(rng, cache, noise=noise)
        else:
            # Two prefix passes, the simple reference path (kept for timing comparison).
            prefix_embs, prefix_mask = self.vla.extract_prefix_embeddings(
                rng, observation, train=False, image_only=True
            )
            z_rl = self._encode(prefix_embs, prefix_mask)
            actions = self.vla.sample_actions(rng, observation, noise=noise)
        return actions, z_rl

    def _encode(self, prefix_embs: jnp.ndarray, prefix_mask: jnp.ndarray) -> jnp.ndarray:
        return self.rlt_module(prefix_embs.astype(jnp.float32), prefix_mask, method="encode", train=False)


def _load_params(params_path: pathlib.Path, *, allow_random_rlt: bool) -> tuple[dict, bool]:
    """Host-side restore of a Stage 1 checkpoint ({vla, rlt_module}) or a plain VLA checkpoint.

    Returns (params with the vla subtree in bfloat16, whether trained RL-token weights were found).
    """
    params = _model.restore_params(params_path, restore_type=np.ndarray)
    if "vla" not in params:
        params = {"vla": params}
    has_rlt = "rlt_module" in params
    if not has_rlt and not allow_random_rlt:
        raise ValueError(
            f"{params_path} has no rlt_module weights. Pass a Stage 1 checkpoint, or allow a random encoder "
            "(timing only)."
        )
    params["vla"] = jax.tree.map(lambda x: np.asarray(x).astype(jnp.bfloat16), params["vla"])
    return params, has_rlt


def load_rlt_model(
    config: _config.TrainConfig,
    checkpoint_dir: pathlib.Path | str,
    *,
    shared_prefix: bool = True,
    allow_random_rlt: bool = False,
    seed: int = 0,
) -> tuple[RLTInferenceModel, bool]:
    """Loads the model; returns (model, whether the RL-token weights are trained)."""
    params_path = pathlib.Path(checkpoint_dir) / "params"
    rlt_config = create_rlt_config(config)
    prefix_seq_len = infer_prefix_seq_len(config.model)
    logging.info("RLT config: %s, prefix_seq_len: %d", rlt_config, prefix_seq_len)

    vla_model = nnx.eval_shape(config.model.create, jax.random.key(seed))
    model = RLTInferenceModel(
        vla_model,
        rlt_config,
        rngs=nnx.Rngs(jax.random.key(seed)),
        prefix_seq_len=prefix_seq_len,
        shared_prefix=shared_prefix,
    )

    logging.info("Loading params from %s", params_path)
    loaded, has_rlt = _load_params(params_path, allow_random_rlt=allow_random_rlt)
    if not has_rlt:
        logging.warning("No rlt_module weights in %s: the RL-token encoder is RANDOM (timing only).", params_path)

    graphdef, state = nnx.split(model)
    expected = traverse_util.flatten_dict(state.to_pure_dict())
    got = traverse_util.flatten_dict(loaded)
    missing = [k for k in expected if k not in got and not (k[0] == "rlt_module" and not has_rlt)]
    if missing:
        raise ValueError(f"Checkpoint is missing {len(missing)} params, e.g. {missing[:3]}")
    # The random encoder from lazy_init stays where the checkpoint has none.
    merged = {k: got.get(k, v) for k, v in expected.items()}
    for k, v in merged.items():
        if hasattr(expected[k], "shape") and tuple(np.shape(v)) != tuple(expected[k].shape):
            raise ValueError(f"Shape mismatch for {k}: checkpoint {np.shape(v)}, model {expected[k].shape}")
    state.replace_by_pure_dict(jax.device_put(traverse_util.unflatten_dict(merged)))
    return nnx.merge(graphdef, state), has_rlt


class RLTPolicy(_base_policy.BasePolicy):
    """Returns z_rl, the reference chunk and the input state per observation.

    Single: obs dict -> result dict. Batch: {"batch": [obs, ...]} -> {"batch_results": [...]}, padded to a
    pre-compiled batch size (used by rlt_online_rl to backfill features at episode end).
    """

    def __init__(
        self,
        model: RLTInferenceModel,
        *,
        transforms: Sequence[_transforms.DataTransformFn] = (),
        output_transforms: Sequence[_transforms.DataTransformFn] = (),
        action_dim: int,
        compiled_batch_sizes: Sequence[int] = (1,),
        rng: at.KeyArrayLike | None = None,
        metadata: dict[str, Any] | None = None,
    ):
        self._model = model
        self._input_transform = _transforms.compose(transforms)
        self._output_transform = _transforms.compose(output_transforms)
        self._action_dim = action_dim
        self._compiled_batch_sizes = sorted(compiled_batch_sizes)
        self._rng = rng if rng is not None else jax.random.key(0)
        self._infer_fn = nnx_utils.module_jit(model.infer)
        self._metadata = metadata or {}

    @override
    def infer(self, obs: dict) -> dict:
        if "batch" in obs:
            return self._infer_batch(obs["batch"])
        return self._infer_batch([obs])["batch_results"][0]

    def _pad_size(self, n: int) -> int:
        return next((s for s in self._compiled_batch_sizes if s >= n), n)

    def _infer_batch(self, obs_list: list[dict]) -> dict:
        n = len(obs_list)
        if n == 0:
            return {"batch_results": []}
        start = time.monotonic()
        raw_states = [np.asarray(o["state"], dtype=np.float32).reshape(-1) for o in obs_list]
        transformed = [self._input_transform(jax.tree.map(lambda x: x, o)) for o in obs_list]
        padded = self._pad_size(n)
        transformed += [transformed[-1]] * (padded - n)
        inputs = jax.tree.map(lambda *xs: jnp.stack([jnp.asarray(x) for x in xs]), *transformed)

        self._rng, sample_rng = jax.random.split(self._rng)
        actions, z_rl = self._infer_fn(sample_rng, _model.Observation.from_dict(inputs))
        actions = np.asarray(actions)[:n]
        z_rl = np.asarray(z_rl)[:n]
        states = np.asarray(inputs["state"])[:n]
        infer_ms = (time.monotonic() - start) * 1000

        results = []
        for i in range(n):
            out = self._output_transform({"state": states[i], "actions": actions[i]})
            results.append(
                {
                    "z_rl": z_rl[i].reshape(-1).astype(np.float32),
                    "proprio": raw_states[i],
                    "ref_chunk": np.asarray(out["actions"])[:, : self._action_dim].astype(np.float32),
                    "policy_timing": {"infer_ms": infer_ms / n},
                }
            )
        return {"batch_results": results, "batch_size": n, "padded_size": padded, "total_infer_ms": infer_ms}

    @property
    def metadata(self) -> dict[str, Any]:
        return self._metadata


def create_rlt_policy(
    config: _config.TrainConfig,
    checkpoint_dir: pathlib.Path | str,
    *,
    shared_prefix: bool = True,
    allow_random_rlt: bool = False,
    action_dim: int = 7,
    compiled_batch_sizes: Sequence[int] = (1,),
    default_prompt: str | None = None,
) -> RLTPolicy:
    """Same input/output transforms and norm stats (from the checkpoint's assets) as create_trained_policy."""
    model, has_rlt = load_rlt_model(
        config, checkpoint_dir, shared_prefix=shared_prefix, allow_random_rlt=allow_random_rlt
    )
    data_config = config.data.create(config.assets_dirs, config.model)
    if data_config.asset_id is None:
        raise ValueError("Asset id is required to load norm stats.")
    norm_stats = _checkpoints.load_norm_stats(pathlib.Path(checkpoint_dir) / "assets", data_config.asset_id)
    rlt_config = create_rlt_config(config)
    return RLTPolicy(
        model,
        transforms=[
            lambda data: {**data, "state": np.asarray(data["state"])[..., :action_dim]},
            _transforms.InjectDefaultPrompt(default_prompt),
            *data_config.data_transforms.inputs,
            _transforms.Normalize(norm_stats, use_quantiles=data_config.use_quantile_norm),
            *data_config.model_transforms.inputs,
        ],
        output_transforms=[
            *data_config.model_transforms.outputs,
            _transforms.Unnormalize(norm_stats, use_quantiles=data_config.use_quantile_norm),
            *data_config.data_transforms.outputs,
        ],
        action_dim=action_dim,
        compiled_batch_sizes=compiled_batch_sizes,
        metadata={
            **(config.policy_metadata or {}),
            "has_rl_token": True,
            "rl_token_trained": has_rlt,
            "z_dim": rlt_config.num_rl_tokens * rlt_config.embed_dim,
            "action_dim": action_dim,
            "chunk_len": config.model.action_horizon,
            "shared_prefix": shared_prefix,
            "supports_batch": True,
        },
    )
