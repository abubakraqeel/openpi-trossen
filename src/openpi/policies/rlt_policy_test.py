import os

os.environ["JAX_PLATFORMS"] = "cpu"

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import openpi.models.model as _model
from openpi.policies import rlt_policy
from openpi.training import config as _config


@pytest.fixture(scope="module")
def setup():
    config = _config.get_config("debug_rlt")
    rlt_config = rlt_policy.create_rlt_config(config)
    seq_len = rlt_policy.infer_prefix_seq_len(config.model)
    vla = config.model.create(jax.random.key(0))
    # The SigLIP output head is zero-initialised, so pixels would not reach the prefix at all.
    graphdef, state = nnx.split(vla)
    params = state.to_pure_dict()
    head = params["PaliGemma"]["img"]["head"]
    head["kernel"] = jax.random.normal(jax.random.key(2), head["kernel"].shape) * 0.02
    state.replace_by_pure_dict(params)
    vla = nnx.merge(graphdef, state)
    model = rlt_policy.RLTInferenceModel(vla, rlt_config, rngs=nnx.Rngs(1), prefix_seq_len=seq_len)
    return config, model


def _obs(config, batch_size=1, seed=0):
    obs = config.model.fake_obs(batch_size)
    keys = jax.random.split(jax.random.key(seed), len(obs.images) + 1)
    images = {
        name: jax.random.uniform(k, img.shape, minval=-1.0, maxval=1.0)
        for k, (name, img) in zip(keys[:-1], obs.images.items(), strict=True)
    }
    state = jax.random.normal(keys[-1], obs.state.shape)
    return obs.replace(images=images, state=state)


def _with_mask(obs, name, *, valid):
    return obs.replace(image_masks={**obs.image_masks, name: jnp.full_like(obs.image_masks[name], valid)})


def _with_image(obs, name, image):
    return obs.replace(images={**obs.images, name: image})


def test_shared_prefix_matches_two_pass(setup):
    config, model = setup
    obs = _obs(config, batch_size=2)
    noise = jax.random.normal(jax.random.key(3), (2, config.model.action_horizon, config.model.action_dim))

    model.shared_prefix = True
    actions_shared, z_shared = model.infer(jax.random.key(0), obs, noise=noise)
    model.shared_prefix = False
    actions_two, z_two = model.infer(jax.random.key(0), obs, noise=noise)
    model.shared_prefix = True

    assert actions_shared.shape == (2, config.model.action_horizon, config.model.action_dim)
    assert z_shared.shape == (2, config.rlt_num_tokens, config.rlt_embed_dim)
    np.testing.assert_allclose(np.asarray(actions_shared), np.asarray(actions_two), atol=1e-5)
    np.testing.assert_allclose(np.asarray(z_shared), np.asarray(z_two), atol=1e-5)


def test_z_rl_ignores_masked_camera(setup):
    """The fix: pixels of a camera slot with image_mask False must not change z_rl."""
    config, model = setup
    name = "left_wrist_0_rgb"
    obs = _with_mask(_obs(config), name, valid=False)
    other = _with_image(obs, name, -obs.images[name])

    _, z = model.infer(jax.random.key(0), obs)
    _, z_other = model.infer(jax.random.key(0), other)
    np.testing.assert_allclose(np.asarray(z), np.asarray(z_other), atol=1e-6)

    # Sanity check: the same change to a valid camera does change z_rl.
    valid = _with_mask(obs, name, valid=True)
    _, z_a = model.infer(jax.random.key(0), valid)
    _, z_b = model.infer(jax.random.key(0), _with_image(valid, name, -valid.images[name]))
    assert not np.allclose(np.asarray(z_a), np.asarray(z_b), atol=1e-6)


def test_policy_batch_padding_and_outputs(setup):
    config, model = setup
    obs = _obs(config, batch_size=3)
    obs_list = [jax.tree.map(lambda x, i=i: np.asarray(x[i]), obs.to_dict()) for i in range(3)]
    policy = rlt_policy.RLTPolicy(model, action_dim=7, compiled_batch_sizes=(1, 4))

    result = policy.infer({"batch": obs_list})
    assert result["batch_size"] == 3
    assert result["padded_size"] == 4
    assert len(result["batch_results"]) == 3
    for i, r in enumerate(result["batch_results"]):
        assert r["z_rl"].shape == (config.rlt_num_tokens * config.rlt_embed_dim,)
        assert r["ref_chunk"].shape == (config.model.action_horizon, 7)
        np.testing.assert_array_equal(r["proprio"], obs_list[i]["state"])
        assert np.all(np.isfinite(r["ref_chunk"]))

    single = policy.infer(obs_list[0])
    assert single["z_rl"].shape == result["batch_results"][0]["z_rl"].shape
    assert single["policy_timing"]["infer_ms"] > 0


def test_load_params_wraps_plain_vla_and_requires_rlt(monkeypatch, tmp_path):
    plain = {"PaliGemma": {"w": np.ones((2, 2), np.float32)}}
    monkeypatch.setattr(_model, "restore_params", lambda *a, **k: {k2: dict(v) for k2, v in plain.items()})

    with pytest.raises(ValueError, match="no rlt_module"):
        rlt_policy._load_params(tmp_path, allow_random_rlt=False)  # noqa: SLF001

    params, has_rlt = rlt_policy._load_params(tmp_path, allow_random_rlt=True)  # noqa: SLF001
    assert not has_rlt
    assert params["vla"]["PaliGemma"]["w"].dtype == jnp.bfloat16

    stage1 = {"vla": {"PaliGemma": {"w": np.ones((2, 2), np.float32)}}, "rlt_module": {"b": np.ones(3, np.float32)}}
    monkeypatch.setattr(_model, "restore_params", lambda *a, **k: stage1)
    params, has_rlt = rlt_policy._load_params(tmp_path, allow_random_rlt=False)  # noqa: SLF001
    assert has_rlt
    assert params["rlt_module"]["b"].dtype == np.float32


def _save_checkpoint(path, params, *, with_rlt: bool):
    import orbax.checkpoint as ocp

    from openpi.shared import normalize as _normalize

    params = params if with_rlt else params["vla"]
    with ocp.PyTreeCheckpointer() as ckptr:
        ckptr.save(path / "params", {"params": params})
    stats = _normalize.NormStats(mean=np.zeros(7), std=np.ones(7), q01=-np.ones(7) * 2, q99=np.ones(7) * 2)
    _normalize.save(path / "assets" / "local" / "exp3", {"state": stats, "actions": stats})


def _robot_obs(seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    return {
        "images": {cam: rng.integers(0, 256, (3, 480, 640), dtype=np.uint8) for cam in ("cam_high", "cam_right_wrist")},
        "state": rng.uniform(-1, 1, 7).astype(np.float32),
        "prompt": "insert the servo cover into the slot",
    }


@pytest.mark.parametrize("with_rlt", [True, False])
def test_create_rlt_policy_from_checkpoint(tmp_path, with_rlt):
    """rlt_pi05_exp03's transforms and loading, with a dummy-size model saved in openpi's checkpoint format."""
    import dataclasses

    import flax.traverse_util as traverse_util

    from openpi.models import pi0_config

    config = dataclasses.replace(
        _config.get_config("rlt_pi05_exp03"),
        model=pi0_config.Pi0Config(pi05=True, paligemma_variant="dummy", action_expert_variant="dummy"),
        rlt_embed_dim=64,
        rlt_input_dim=64,
    )
    rlt_config = rlt_policy.create_rlt_config(config)
    source = rlt_policy.RLTInferenceModel(
        config.model.create(jax.random.key(5)),
        rlt_config,
        rngs=nnx.Rngs(6),
        prefix_seq_len=rlt_policy.infer_prefix_seq_len(config.model),
    )
    saved = jax.device_get(nnx.state(source).to_pure_dict())
    _save_checkpoint(tmp_path, saved, with_rlt=with_rlt)

    if not with_rlt:
        with pytest.raises(ValueError, match="no rlt_module"):
            rlt_policy.create_rlt_policy(config, tmp_path)
    policy = rlt_policy.create_rlt_policy(config, tmp_path, allow_random_rlt=not with_rlt)
    assert policy.metadata["rl_token_trained"] == with_rlt
    assert policy.metadata["z_dim"] == 64

    loaded = traverse_util.flatten_dict(jax.device_get(nnx.state(policy._model).to_pure_dict()))  # noqa: SLF001
    flat_saved = traverse_util.flatten_dict(saved)
    for key, value in loaded.items():
        if key[0] == "vla":
            assert value.dtype == jnp.bfloat16, key
            np.testing.assert_array_equal(value, np.asarray(flat_saved[key]).astype(jnp.bfloat16), err_msg=str(key))
        elif with_rlt:
            assert value.dtype == np.float32, key
            np.testing.assert_array_equal(value, flat_saved[key], err_msg=str(key))

    obs = _robot_obs()
    result = policy.infer(obs)
    assert result["z_rl"].shape == (64,)
    assert result["ref_chunk"].shape == (config.model.action_horizon, 7)
    assert np.all(np.isfinite(result["ref_chunk"]))
    np.testing.assert_array_equal(result["proprio"], obs["state"])

    # Velocities appended to the state reach proprio only: the VLA sees the 7 positions it was trained on.
    long_obs = {**obs, "state": np.concatenate([obs["state"], np.full(7, 5.0, np.float32)])}
    long_result = policy.infer(long_obs)
    np.testing.assert_array_equal(long_result["proprio"], long_obs["state"])
    np.testing.assert_allclose(long_result["z_rl"], result["z_rl"], atol=1e-6)
