import dataclasses
import os
import pathlib

import flax.traverse_util as traverse_util
import jax
import numpy as np

os.environ["JAX_PLATFORMS"] = "cpu"

from openpi.training import config as _config
from openpi.training import sharding

from . import train_rlt


def _flat(state) -> dict:
    return traverse_util.flatten_dict(jax.device_get(state.params.to_pure_dict()))


def test_train_step_updates_only_rl_token():
    config = _config._CONFIGS_DICT["debug_rlt"]  # noqa: SLF001
    mesh = sharding.make_mesh(config.fsdp_devices)
    state, _ = train_rlt.init_train_state(config, jax.random.key(0), mesh, resume=False)
    before = _flat(state)

    # fake_obs marks every camera valid (the fake data loader masks every camera out).
    batch = (config.model.fake_obs(2), config.model.fake_act(2))
    new_state, info = train_rlt.train_step(config, jax.random.key(1), state, batch)
    after = _flat(new_state)

    assert float(info["loss"]) > 0
    assert np.isfinite(float(info["loss"]))
    assert float(info["grad_norm"]) > 0

    vla_keys = [k for k in before if k[0] == "vla"]
    rlt_keys = [k for k in before if k[0] == "rlt_module"]
    assert vla_keys
    assert rlt_keys
    for k in vla_keys:
        np.testing.assert_array_equal(before[k], after[k], err_msg=str(k))
    assert any(not np.array_equal(before[k], after[k]) for k in rlt_keys)


def test_main_and_resume(tmp_path: pathlib.Path):
    config = dataclasses.replace(
        _config._CONFIGS_DICT["debug_rlt"],  # noqa: SLF001
        checkpoint_base_dir=str(tmp_path / "checkpoint"),
        exp_name="test",
        overwrite=False,
        resume=False,
        num_train_steps=2,
        log_interval=1,
    )
    train_rlt.main(config)

    config = dataclasses.replace(config, resume=True, num_train_steps=4)
    train_rlt.main(config)
