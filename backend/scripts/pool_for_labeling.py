"""Pool the top 20 results of every mode for each genre/mood query into blind labeling sheets.

    python scripts/pool_for_labeling.py --annotators monica varsha

Writes data/eval/to_label_<annotator>.csv (shuffled with seed 42, no mode information).
Each annotator fills the `relevant` column with 1 or 0, independently. Then run scripts/kappa.py.
"""
from __future__ import annotations

import argparse

import _bootstrap  # noqa: F401
import pandas as pd

from soundscene import config
from soundscene.index import load
from soundscene.metrics import load_queries
from soundscene.search import search

POOL_DEPTH = 20


def build_pool(depth: int = POOL_DEPTH) -> pd.DataFrame:
    paths = config.get_paths()
    idx = load()
    queries = load_queries(paths.queries_csv, None)
    queries = queries[queries["type"].isin(["genre", "mood"])]
    rows = []
    for _, q in queries.iterrows():
        seen: set[str] = set()
        for mode in config.SEARCH_MODES:
            for hit in search(q["query"], k=depth, mode=mode, idx=idx)["tracks"]:
                if hit["id"] not in seen:
                    seen.add(hit["id"])
                    rows.append({"qid": q["qid"], "query": q["query"], "doc_id": hit["id"], "title": hit["title"],
                                 "artist": hit["artist"], "tags": ", ".join(hit["tags"][:6]), "relevant": ""})
    pool = pd.DataFrame(rows, columns=["qid", "query", "doc_id", "title", "artist", "tags", "relevant"])
    return pool.sample(frac=1.0, random_state=config.SEED).reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotators", nargs="+", default=["A", "B"])
    parser.add_argument("--force", action="store_true", help="overwrite existing sheets")
    args = parser.parse_args()
    pool = build_pool()
    if pool.empty:
        raise SystemExit("No genre/mood queries in data/eval/queries.csv.")
    eval_dir = config.get_paths().eval
    for name in args.annotators:
        path = eval_dir / f"to_label_{name}.csv"
        if path.exists() and not args.force:
            print(f"skip {path} (exists; use --force to overwrite)")
            continue
        pool.to_csv(path, index=False)
        print(f"wrote {path} ({len(pool)} rows, {pool['qid'].nunique()} queries)")


if __name__ == "__main__":
    main()
