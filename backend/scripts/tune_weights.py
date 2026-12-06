"""Phase 6: grid-search the scoring weights on the dev split (mode=full), maximizing MAP.

Each w_i in {0, 0.05, ..., 0.6} with sum(w) = 1; ties broken by higher nDCG@10, then by the
smallest L1 distance to config.DEFAULT_WEIGHTS (offline queries have no session, so the profile
weight never changes a ranking and many vectors tie exactly).
Writes processed/weights.json (read automatically by config.load_weights) and prints the top 5.

    python scripts/tune_weights.py
"""
from __future__ import annotations

import argparse
import itertools
import json

import _bootstrap  # noqa: F401
import numpy as np
import pandas as pd
from tqdm import tqdm

from soundscene import config
from soundscene.index import load
from soundscene.metrics import RESULT_KIND, average_precision, load_queries, ndcg_at, ranked_ids, relevant_set
from soundscene.search import prepare, rank


def grid(step: float, max_w: float, n: int = 5) -> list[tuple[float, ...]]:
    units, cap = round(1 / step), round(max_w / step)
    out = []
    for combo in itertools.product(range(cap + 1), repeat=n - 1):
        last = units - sum(combo)
        if 0 <= last <= cap:
            out.append(tuple(round(c * step, 4) for c in (*combo, last)))
    return out


def tune(step: float = 0.05, max_w: float = 0.6, split: str = "dev") -> pd.DataFrame:
    paths = config.get_paths()
    idx = load()
    queries = load_queries(paths.queries_csv, split)
    qrels = pd.read_csv(paths.qrels_csv, dtype=str) if paths.qrels_csv.exists() else pd.DataFrame(
        columns=["qid", "doc_id", "relevant"])
    prepared = []
    for _, q in queries.iterrows():
        rel = relevant_set(q, idx, qrels)
        if rel:
            prepared.append((prepare(q["query"], idx), RESULT_KIND[q["type"]], rel))
    if not prepared:
        raise SystemExit(f"No evaluable {split} queries in {paths.queries_csv}.")

    rows = []
    for w in tqdm(grid(step, max_w), desc=f"grid ({len(prepared)} {split} queries)"):
        aps, ndcgs = [], []
        for prep, kind, rel in prepared:
            ranked = ranked_ids(rank(prep, kind, idx, "full", config.TOP_K, w), kind)
            aps.append(average_precision(ranked, rel))
            ndcgs.append(ndcg_at(ranked, rel))
        dist = float(np.abs(np.subtract(w, config.DEFAULT_WEIGHTS)).sum())
        rows.append({**dict(zip(config.WEIGHT_NAMES, w)), "MAP": float(np.mean(aps)),
                     "nDCG@10": float(np.mean(ndcgs)), "dist_default": round(dist, 4)})
    df = pd.DataFrame(rows)
    df["MAP_r"], df["nDCG_r"] = df["MAP"].round(6), df["nDCG@10"].round(6)
    df = df.sort_values(["MAP_r", "nDCG_r", "dist_default"], ascending=[False, False, True], kind="stable")
    return df.drop(columns=["MAP_r", "nDCG_r"]).reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--step", type=float, default=0.05)
    parser.add_argument("--max-weight", type=float, default=0.6)
    args = parser.parse_args()

    results = tune(args.step, args.max_weight)
    best = results.iloc[0]
    payload = {
        "weights": {n: float(best[n]) for n in config.WEIGHT_NAMES},
        "dev_MAP": float(best["MAP"]),
        "dev_nDCG@10": float(best["nDCG@10"]),
        "grid": {"step": args.step, "max_weight": args.max_weight, "size": len(results)},
    }
    path = config.get_paths().weights_json
    path.write_text(json.dumps(payload, indent=2))
    print("\nTop 5 weight vectors (bm25, tag, profile, graph, pop):")
    print(results.head(5).to_string(index=False, float_format="%.3f"))
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
