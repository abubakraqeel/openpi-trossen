import jax
import jax.numpy as jnp
import optax

from openpi.models import rl_token

_CONFIG = rl_token.RLTokenConfig(num_rl_tokens=1, num_layers=2, embed_dim=64, input_dim=64, num_heads=4)
_BATCH, _SEQ, _DIM = 2, 16, 64


def _init(embs, mask):
    model = rl_token.RLTokenModel(config=_CONFIG)
    params = model.init(jax.random.key(0), embs, mask, train=False)
    return model, params


def _inputs():
    embs = jax.random.normal(jax.random.key(1), (_BATCH, _SEQ, _DIM))
    mask = jnp.ones((_BATCH, _SEQ), dtype=jnp.bool_).at[:, _SEQ // 2 :].set(False)
    return embs, mask


def test_shapes():
    embs, mask = _inputs()
    model, params = _init(embs, mask)
    z_rl = model.apply(params, embs, mask, train=False, method=model.encode)
    assert z_rl.shape == (_BATCH, 1, _DIM)
    recon = model.apply(params, z_rl, _SEQ, train=False, method=model.decode)
    assert recon.shape == (_BATCH, _SEQ, _DIM)


def test_masked_tokens_do_not_matter():
    embs, mask = _inputs()
    model, params = _init(embs, mask)
    # Replace the masked half with unrelated values.
    noisy = embs.at[:, _SEQ // 2 :].set(100.0 * jax.random.normal(jax.random.key(2), (_BATCH, _SEQ // 2, _DIM)))

    z_a = model.apply(params, embs, mask, train=False, method=model.encode)
    z_b = model.apply(params, noisy, mask, train=False, method=model.encode)
    assert jnp.allclose(z_a, z_b, atol=1e-5)

    loss_a, _ = model.apply(params, embs, mask, train=False, method=model.loss)
    loss_b, _ = model.apply(params, noisy, mask, train=False, method=model.loss)
    assert jnp.allclose(loss_a, loss_b, atol=1e-5)


def test_overfits_one_batch():
    embs, mask = _inputs()
    model, params = _init(embs, mask)
    tx = optax.adam(1e-3)
    opt_state = tx.init(params)

    @jax.jit
    def step(params, opt_state):
        (loss, _), grads = jax.value_and_grad(
            lambda p: model.apply(p, embs, mask, train=False, method=model.loss), has_aux=True
        )(params)
        updates, opt_state = tx.update(grads, opt_state, params)
        return optax.apply_updates(params, updates), opt_state, loss

    first = None
    for _ in range(200):
        params, opt_state, loss = step(params, opt_state)
        first = loss if first is None else first
    assert loss < 0.2 * first
