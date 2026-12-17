"""Offline check of the RLT critic on a run's replay (no robot, no services).

Loads a learner checkpoint and the run's replay journal, rebuilds each episode in order, and computes with the
learner's own code (ActionRepresentationAdapter.prepare_training_batch, TwinCritic.q_values, ChunkActor.actor_mean):
  Q_exec  min of the twin critics for the executed chunk
  Q_ref   the same for the VLA reference chunk
  Q_actor the same for the actor's chunk (current actor weights, full reference given)
  G       the observed discounted return from that chunk on (gamma per step, reward on the last step of successes)
Prints per-episode summaries and the comparisons: successes vs failures, calibration (Q_exec - G), and whether the
critic prefers the actor's chunk over the reference in episodes that then failed.

    PYTHONPATH=rlt_online_rl/src XLA_PYTHON_CLIENT_MEM_FRACTION=0.05 uv run --no-sync python \
        rlt_online_rl/scripts/critic_check.py --run <run dir> --config rlt_online_rl/configs/tasks/exp03/online_rl.yaml \
        [--checkpoint checkpoints/latest.pkl] [--out critic_check.json]
"""
import argparse
from collections import defaultdict
import json
import os
import pickle

import jax
import jax.numpy as jnp
import numpy as np

from rlt_online_rl.action_representation import ActionRepresentationAdapter
from rlt_online_rl.config import load_system_config_yaml
from rlt_online_rl.trainer import _make_networks, _tree_to_jax


def episode_returns(rewards: np.ndarray, done: np.ndarray, gamma: float) -> np.ndarray:
    """Discounted return from each chunk start, in episode order; rewards [n, C]."""
    n, c = rewards.shape
    within = (rewards * gamma ** np.arange(c)).sum(1)
    g = np.zeros(n)
    nxt = 0.0
    for i in range(n - 1, -1, -1):
        nxt = 0.0 if done[i] else nxt
        g[i] = within[i] + gamma**c * nxt
        nxt = g[i]
    return g


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoint", default="checkpoints/latest.pkl")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)

    rl = load_system_config_yaml(args.config).rl
    adapter = ActionRepresentationAdapter.from_config(rl)
    actor, critic = _make_networks(rl)
    with open(os.path.join(args.run, args.checkpoint), "rb") as f:
        ck = pickle.load(f)
    critic_params = _tree_to_jax(ck["state"]["critic_params"])
    actor_params = _tree_to_jax(ck["state"]["actor_params"])

    eps = defaultdict(list)
    with open(os.path.join(args.run, "replay/replay_journal.pkl"), "rb") as f:
        while True:
            try:
                rec = pickle.load(f)
            except EOFError:
                break
            eps[int(rec["episode_id"])].append(rec)

    q_fn = jax.jit(lambda z, p, a: jnp.minimum(*critic.q_values(critic_params, z, p, a)))
    act_fn = jax.jit(lambda z, p, r: actor.actor_mean(actor_params, z, p, r))

    rows = []
    for e in sorted(eps):
        recs = sorted(eps[e], key=lambda r: int(r["step_id"]))
        batch = {k: np.stack([np.asarray(r[k], dtype=np.float32) for r in recs])
                 for k in ("z_rl", "proprio", "ref_chunk", "action_chunk", "next_proprio", "next_ref_chunk")}
        batch = adapter.prepare_training_batch(batch) if adapter is not None else batch
        z, p = jnp.asarray(batch["z_rl"]), jnp.asarray(batch["proprio"])
        q_exec = np.asarray(q_fn(z, p, jnp.asarray(batch["action_chunk"])))
        q_ref = np.asarray(q_fn(z, p, jnp.asarray(batch["ref_chunk"])))
        q_act = np.asarray(q_fn(z, p, act_fn(z, p, jnp.asarray(batch["ref_chunk"]))))
        rewards = np.stack([np.asarray(r["rewards"], dtype=np.float32) for r in recs])
        done = np.array([bool(r["done"]) for r in recs])
        g = episode_returns(rewards, done, rl.gamma)
        success = int(rewards.sum() > 0)
        last = slice(max(0, len(recs) - 10), len(recs))
        rows.append({
            "episode": e, "phase": "warmup" if e < 14 else "online", "success": success, "chunks": len(recs),
            "q_exec_last10": float(q_exec[last].mean()), "g_last10": float(g[last].mean()),
            "q_exec_mean": float(q_exec.mean()), "g_mean": float(g.mean()),
            "bias_mean": float((q_exec - g).mean()),
            "actor_minus_ref_mean": float((q_act - q_ref).mean()),
            "q_exec_first": float(q_exec[0]), "q_exec_end": float(q_exec[-1]),
        })

    print("episode phase   s chunks | Q_exec last10  G last10 | Q-G mean | Q(actor)-Q(ref) mean | Q first -> last")
    for r in rows:
        print("%5d   %-6s %d %5d  |   %6.3f      %6.3f   | %+6.3f  |       %+7.4f        | %6.3f -> %6.3f" % (
            r["episode"], r["phase"], r["success"], r["chunks"], r["q_exec_last10"], r["g_last10"], r["bias_mean"],
            r["actor_minus_ref_mean"], r["q_exec_first"], r["q_exec_end"]))

    def summary(sel, name):
        if not sel:
            return
        s = [r for r in sel if r["success"]]; fl = [r for r in sel if not r["success"]]
        mean = lambda xs, k: float(np.mean([x[k] for x in xs])) if xs else float("nan")
        pairs = [(a["q_exec_last10"] > b["q_exec_last10"]) for a in s for b in fl]
        print(f"\n{name}: {len(s)} successes, {len(fl)} failures")
        print("  Q_exec last 10 chunks: successes %.3f, failures %.3f; P(success ranked above failure) %.2f"
              % (mean(s, "q_exec_last10"), mean(fl, "q_exec_last10"), np.mean(pairs) if pairs else float("nan")))
        print("  observed G last 10 chunks: successes %.3f, failures %.3f" % (mean(s, "g_last10"), mean(fl, "g_last10")))
        print("  calibration Q-G (all chunks): successes %+.3f, failures %+.3f" % (mean(s, "bias_mean"), mean(fl, "bias_mean")))
        print("  Q(actor)-Q(ref): successes %+.4f, failures %+.4f" % (mean(s, "actor_minus_ref_mean"), mean(fl, "actor_minus_ref_mean")))

    summary(rows, "All episodes")
    summary([r for r in rows if r["phase"] == "online"], "Online episodes")
    print("\ncheckpoint step", ck["state"]["global_step"], "actor_version", ck["state"]["actor_version"])
    if args.out:
        with open(args.out, "w") as f:
            json.dump({"checkpoint_step": ck["state"]["global_step"], "rows": rows}, f, indent=1)


assert np.allclose(episode_returns(np.array([[0.0, 0.0], [0.0, 1.0]]), np.array([False, True]), 0.5), [0.5**2 * 0.5, 0.5])

if __name__ == "__main__":
    main()
