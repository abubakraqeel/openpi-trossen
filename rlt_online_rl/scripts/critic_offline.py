"""Offline critic study: replay a run's history with the learner's own train_step and score the critic as it learns.

No robot and no services. The schedule follows the live run: the warm-up episodes (episode id < --online-start)
fill replay, then --warmup-updates updates with the warm-up loss weights; then each online episode is added in
order and followed by (updates per transition) x (its transitions) updates with the online weights. Batches are
uniform over the replay so far, as the live replay samples. The data are fixed (the recorded chunks), so only the
learner differs between variants.

Variants (--variant):
  base       the learner as configured
  clip       TD target clipped to [0, 1]: rewards are 0 or 1 on an episode's last step, so no return exceeds 1
  time       elapsed time as a fraction of the 60 s limit appended to proprio (chunk index x cycle / limit): the
             time limit makes the outcome depend on time, which the critic's input otherwise lacks
  clip_time  both
  utd1       1 update per new transition instead of grad_updates_per_cycle
  peb        a timeout is not a terminal state: its last chunk bootstraps from the next state (partial-episode
             bootstrapping, Pardo et al. 2018); timeouts are the episodes whose last line in the run's
             metrics/chunks.jsonl has end "timeout"
  clip_peb   clip and peb
  bc10       online BC weight 10 instead of 5 (the warm-up value), so the actor stays closer to the VLA online
  smooth     TD3 target policy smoothing (Fujimoto et al. 2018, Sec. 5.3): the target action is the target actor's
             mean plus clip(N(0, 0.2), -0.5, 0.5) in normalised action units, instead of fixed_std (0.002) noise
  ofn        output feature normalisation of the critic (Hussing et al. 2024, Sec. 4.1): the last hidden features are
             scaled to unit L2 norm before the output layer; the actor is unchanged

Scores after every --eval-every online episodes, on the online episodes seen so far (in-sample) and on the next
--heldout online episodes (not trained on yet):
  rank_last10  P(success ranked above failure) on the mean critic value of the last 10 chunks (as critic_check)
  rank_first5  the same on the first 5 chunks: predicting the outcome from the start of the episode
  bias_s, bias_f  mean (Q - observed discounted return) over all chunks, successes and failures
  q_over_1     share of chunks with Q > 1
  actor_ref    mean Q(actor chunk) - Q(reference chunk)

    cd third_party/openpi && PYTHONPATH=rlt_online_rl/src XLA_PYTHON_CLIENT_MEM_FRACTION=0.12 uv run --no-sync python \
        rlt_online_rl/scripts/critic_offline.py --run <run dir> --config rlt_online_rl/configs/tasks/exp03/online_rl.yaml \
        --variant base --seed 0 --out <file.json>
"""
import argparse
import dataclasses
import json
import os
import pickle
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from critic_check import episode_returns  # noqa: E402

from rlt_online_rl import networks  # noqa: E402
from rlt_online_rl.action_representation import ActionRepresentationAdapter  # noqa: E402
from rlt_online_rl.config import load_system_config_yaml  # noqa: E402
from rlt_online_rl.trainer import init_train_state, train_step  # noqa: E402

KEYS = ("z_rl", "proprio", "ref_chunk", "action_chunk", "rewards", "done", "next_z_rl", "next_proprio",
        "next_ref_chunk", "source", "source_chunk")
CYCLE_S, LIMIT_S = 0.49, 60.0  # chunk cycle measured 11 Dec; time limit L


def load_journal(path):
    recs = []
    with open(path, "rb") as f:
        while True:
            try:
                recs.append(pickle.load(f))
            except EOFError:
                return recs


def timeout_episodes(run):
    ends = {}
    with open(os.path.join(run, "metrics/chunks.jsonl")) as f:
        for line in f:
            rec = json.loads(line) if line.strip() else {}
            if rec.get("end"):
                ends[int(rec["episode"])] = rec["end"]
    return {e for e, end in ends.items() if end == "timeout"}


def build_arrays(recs, with_time, timeouts=frozenset()):
    """All transitions ordered by (episode, step); proprio gets the elapsed-time fraction when with_time."""
    recs = sorted(recs, key=lambda r: (int(r["episode_id"]), int(r["step_id"])))
    data = {k: np.stack([np.asarray(r[k]) for r in recs]) for k in KEYS}
    data["proprio"] = data["proprio"].astype(np.float32)
    data["next_proprio"] = data["next_proprio"].astype(np.float32)
    episode = np.array([int(r["episode_id"]) for r in recs])
    chunk = np.array([int(r["step_id"]) for r in recs]) // 10
    for e in timeouts:
        data["done"][np.where(episode == e)[0][-1]] = False
    if with_time:
        t = (chunk * CYCLE_S / LIMIT_S).astype(np.float32)[:, None]
        t_next = ((chunk + 1) * CYCLE_S / LIMIT_S).astype(np.float32)[:, None]
        data["proprio"] = np.concatenate([data["proprio"], t], 1)
        data["next_proprio"] = np.concatenate([data["next_proprio"], t_next], 1)
    return data, episode


def score(state, actor, critic, adapter, data, episode, eps, gamma):
    """Per-episode critic values against observed returns; summary over the given episodes."""
    q_fn = jax.jit(lambda cp, z, p, a: jnp.minimum(*critic.q_values(cp, z, p, a)))
    act_fn = jax.jit(lambda ap, z, p, r: actor.actor_mean(ap, z, p, r))
    rows = []
    for e in eps:
        idx = np.where(episode == e)[0]
        b = adapter.prepare_training_batch({k: data[k][idx] for k in KEYS})
        z, p = jnp.asarray(b["z_rl"]), jnp.asarray(b["proprio"])
        q = np.asarray(q_fn(state.critic_params, z, p, jnp.asarray(b["action_chunk"])))
        q_ref = np.asarray(q_fn(state.critic_params, z, p, jnp.asarray(b["ref_chunk"])))
        q_act = np.asarray(q_fn(state.critic_params, z, p, act_fn(state.actor_params, z, p, jnp.asarray(b["ref_chunk"]))))
        g = episode_returns(data["rewards"][idx].astype(np.float64), data["done"][idx].astype(bool), gamma)
        rows.append({"episode": int(e), "success": int(data["rewards"][idx].sum() > 0), "q": q, "g": g,
                     "actor_ref": float((q_act - q_ref).mean())})
    s = [r for r in rows if r["success"]]
    f = [r for r in rows if not r["success"]]

    def rank(sel):
        pairs = [sel(a) > sel(b) for a in s for b in f]
        return float(np.mean(pairs)) if pairs else float("nan")

    allq = np.concatenate([r["q"] for r in rows]) if rows else np.zeros(1)
    mean = lambda xs, fn: float(np.mean([fn(x) for x in xs])) if xs else float("nan")  # noqa: E731
    return {
        "n_success": len(s), "n_failure": len(f),
        "rank_last10": rank(lambda r: r["q"][-10:].mean()),
        "rank_first5": rank(lambda r: r["q"][:5].mean()),
        "q_last10_s": mean(s, lambda r: r["q"][-10:].mean()), "q_last10_f": mean(f, lambda r: r["q"][-10:].mean()),
        "bias_s": mean(s, lambda r: (r["q"] - r["g"]).mean()), "bias_f": mean(f, lambda r: (r["q"] - r["g"]).mean()),
        "q_over_1": float((allq > 1.0).mean()),
        "actor_ref": mean(rows, lambda r: r["actor_ref"]),
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--variant", choices=("base", "clip", "time", "clip_time", "utd1", "peb", "clip_peb", "bc10", "smooth", "ofn"), default="base")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--online-start", type=int, default=14)
    ap.add_argument("--warmup-updates", type=int, default=None, help="default: warmup_post_collect_updates")
    ap.add_argument("--eval-every", type=int, default=10)
    ap.add_argument("--heldout", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--online-limit", type=int, default=None, help="use only the first N online episodes (smoke test)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)

    rl = load_system_config_yaml(args.config).rl
    with_time = args.variant in ("time", "clip_time")
    if with_time:
        rl = dataclasses.replace(rl, proprio_dim=rl.proprio_dim + 1)
    if args.variant in ("clip", "clip_time", "clip_peb"):
        unclipped = networks.build_td_target
        networks.build_td_target = lambda *a, **k: jnp.clip(unclipped(*a, **k), 0.0, 1.0)
    if args.variant == "smooth":
        def smoothed_target(target_actor, target_actor_params, target_critic, target_critic_params, next_z_rl,
                            next_proprio, next_ref_chunk, rewards, done, gamma, rng):
            mu, _ = target_actor.actor_dist(target_actor_params, next_z_rl, next_proprio, next_ref_chunk)
            # shortcut: TD3 also clips the noisy action to the valid range; normalised actions span about -1..1
            noise = jnp.clip(0.2 * jax.random.normal(rng, mu.shape, dtype=mu.dtype), -0.5, 0.5)
            q1, q2 = target_critic.q_values(target_critic_params, next_z_rl, next_proprio, mu + noise)
            bootstrap = (1.0 - done.astype(rewards.dtype)) * gamma ** rewards.shape[-1] * jnp.minimum(q1, q2)
            return networks._discounted_chunk_rewards(rewards, gamma) + bootstrap

        networks.build_td_target = smoothed_target
    if args.variant == "ofn":
        def ofn_apply(self, params, z_rl, proprio, action_chunk):
            batch = z_rl.shape[0]
            action_flat = action_chunk.reshape(batch, self.chunk_len * self.action_dim)
            z_feat = networks._layer_norm(z_rl @ params["z_proj"]["w"] + params["z_proj"]["b"])
            p_feat = jnp.tanh(networks._layer_norm(proprio @ params["proprio_proj"]["w"] + params["proprio_proj"]["b"]))
            a_feat = jnp.tanh(networks._layer_norm(action_flat @ params["action_proj"]["w"] + params["action_proj"]["b"]))
            hidden = jnp.concatenate([z_feat, p_feat, a_feat], axis=-1)
            for layer in params["trunk"]["layers"][:-1]:
                hidden = jax.nn.gelu(networks._layer_norm(hidden @ layer["w"] + layer["b"]))
            hidden = hidden / (jnp.linalg.norm(hidden, axis=-1, keepdims=True) + 1e-6)
            last = params["trunk"]["layers"][-1]
            return (hidden @ last["w"] + last["b"]).squeeze(-1)

        networks.QNetwork.apply = ofn_apply
    if args.variant == "bc10":
        rl = dataclasses.replace(rl, online_bc_weight=10.0)
    per_transition = 1 if args.variant == "utd1" else rl.grad_updates_per_cycle
    warmup_updates = rl.warmup_post_collect_updates if args.warmup_updates is None else args.warmup_updates

    adapter = ActionRepresentationAdapter.from_config(rl)
    q01 = jnp.asarray(adapter.stats.q01, dtype=jnp.float32)
    q99 = jnp.asarray(adapter.stats.q99, dtype=jnp.float32)
    data, episode = build_arrays(load_journal(os.path.join(args.run, "replay/replay_journal.pkl")), with_time,
                                 timeouts=timeout_episodes(args.run) if args.variant in ("peb", "clip_peb") else ())
    state, actor, critic = init_train_state(rl, rng=jax.random.PRNGKey(args.seed))
    rng = np.random.default_rng(args.seed)

    def update(n_updates, size, warm):
        nonlocal state
        for _ in range(n_updates):
            idx = rng.integers(0, size, args.batch_size)
            b = adapter.prepare_training_batch({k: data[k][idx] for k in KEYS})
            b = {k: jnp.asarray(v) for k, v in b.items()}
            state, _ = train_step(
                state, b, actor=actor, critic=critic, rl_config=rl,
                bc_weight=rl.warmup_bc_weight if warm else rl.online_bc_weight,
                q_weight=rl.warmup_q_weight if warm else rl.online_q_weight,
                delta_weight=rl.delta_weight, use_action_adapter=True, action_q01=q01, action_q99=q99)

    online = sorted(e for e in set(episode.tolist()) if e >= args.online_start)[: args.online_limit]
    t0 = time.time()
    update(warmup_updates, int((episode < args.online_start).sum()), warm=True)
    results = []
    for i, e in enumerate(online):
        size = int((episode <= e).sum())
        update(per_transition * int((episode == e).sum()), size, warm=False)
        if (i + 1) % args.eval_every == 0 or e == online[-1]:
            seen = online[: i + 1]
            ahead = online[i + 1: i + 1 + args.heldout]
            res = {"after_episode": e, "updates": int(state.global_step), "minutes": round((time.time() - t0) / 60, 1),
                   "in_sample": score(state, actor, critic, adapter, data, episode, seen, rl.gamma),
                   "heldout": score(state, actor, critic, adapter, data, episode, ahead, rl.gamma) if ahead else None}
            results.append(res)
            ins, ho = res["in_sample"], res["heldout"] or {}
            print(f"[{args.variant} s{args.seed}] ep {e} upd {res['updates']} | in: last10 {ins['rank_last10']:.2f} "
                  f"first5 {ins['rank_first5']:.2f} bias s {ins['bias_s']:+.2f} f {ins['bias_f']:+.2f} "
                  f"Q>1 {ins['q_over_1']:.3f} act-ref {ins['actor_ref']:+.3f} | heldout: "
                  f"last10 {ho.get('rank_last10', float('nan')):.2f} first5 {ho.get('rank_first5', float('nan')):.2f}",
                  flush=True)
    if args.out:
        with open(args.out, "w") as f:
            json.dump({"variant": args.variant, "seed": args.seed, "results": results}, f, indent=1)


if __name__ == "__main__":
    main()
