"""Summarise critic_offline.py results: per variant, blow-ups across seeds and the medians of the scores.

A run counts as blown up when more than BLOWN of its critic values end above 1 (impossible for a 0/1 reward).
    python critic_study_summary.py <folder with <variant>_s<seed>.json> [--csv out.csv]
"""
import argparse
import collections
import csv
import glob
import json
import os

import numpy as np

BLOWN = 0.05
ORDER = ("base", "clip", "time", "clip_time", "utd1", "peb", "clip_peb", "bc10")


def load(folder):
    runs = collections.defaultdict(list)
    for path in sorted(glob.glob(os.path.join(folder, "*.json"))):
        d = json.load(open(path))
        end = d["results"][-1]["in_sample"]
        heldout = {r["after_episode"]: r["heldout"] for r in d["results"] if r["heldout"]}
        runs[d["variant"]].append({
            "seed": d["seed"], "q_over_1": end["q_over_1"], "bias_f": end["bias_f"], "bias_s": end["bias_s"],
            "ho43_last10": heldout[43]["rank_last10"], "ho43_first5": heldout[43]["rank_first5"],
        })
    return runs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--csv")
    args = ap.parse_args()
    runs = load(args.folder)
    rows = []
    for v in [v for v in ORDER if v in runs] + sorted(set(runs) - set(ORDER)):
        rs = runs[v]
        col = lambda k: np.array([r[k] for r in rs])  # noqa: E731
        rows.append({
            "variant": v, "seeds": len(rs), "blown_up": int((col("q_over_1") > BLOWN).sum()),
            "bias_f_median": round(float(np.median(col("bias_f"))), 2), "bias_f_max": round(float(col("bias_f").max()), 2),
            "heldout43_last10_median": round(float(np.median(col("ho43_last10"))), 2),
            "heldout43_last10_min": round(float(col("ho43_last10").min()), 2),
            "heldout43_first5_median": round(float(np.median(col("ho43_first5"))), 2),
            "heldout43_first5_min": round(float(col("ho43_first5").min()), 2),
        })
    keys = list(rows[0])
    print("  ".join(keys))
    for r in rows:
        print("  ".join(str(r[k]) for k in keys))
    if args.csv:
        with open(args.csv, "w", newline="") as f:
            w = csv.DictWriter(f, keys)
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
