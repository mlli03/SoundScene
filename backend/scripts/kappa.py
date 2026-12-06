"""Cohen's kappa between two labelers, and merge their labels into data/eval/qrels_manual.csv.

    python scripts/kappa.py data/eval/to_label_monica.csv data/eval/to_label_varsha.csv
    python scripts/kappa.py A.csv B.csv --resolved data/eval/disagreements.csv

Agreements are kept. Disagreements count as not relevant unless the labelers resolve them:
they are written to data/eval/disagreements.csv with an empty `resolved` column; fill it with
1/0 and rerun with --resolved to apply.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import _bootstrap  # noqa: F401
import pandas as pd
from sklearn.metrics import cohen_kappa_score

from soundscene import config


def read_labels(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    blank = df["relevant"].str.strip() == ""
    if blank.any():
        raise SystemExit(f"{path}: {int(blank.sum())} rows still unlabeled")
    df["relevant"] = df["relevant"].astype(int)
    if not df["relevant"].isin([0, 1]).all():
        raise SystemExit(f"{path}: relevant must be 0 or 1")
    return df[["qid", "doc_id", "relevant"]]


def merge_labels(a: pd.DataFrame, b: pd.DataFrame, resolved: pd.DataFrame | None = None) -> tuple[float, pd.DataFrame, pd.DataFrame]:
    both = a.merge(b, on=["qid", "doc_id"], suffixes=("_a", "_b"), how="inner")
    if len(both) != len(a) or len(both) != len(b):
        print(f"warning: sheets differ ({len(a)} vs {len(b)} rows, {len(both)} in common); using the common rows")
    kappa = float(cohen_kappa_score(both["relevant_a"], both["relevant_b"]))
    both["relevant"] = ((both["relevant_a"] == 1) & (both["relevant_b"] == 1)).astype(int)
    disagree = both[both["relevant_a"] != both["relevant_b"]][["qid", "doc_id", "relevant_a", "relevant_b"]].copy()
    disagree["resolved"] = ""
    if resolved is not None:
        res = resolved[resolved["resolved"].astype(str).str.strip() != ""][["qid", "doc_id", "resolved"]]
        both = both.merge(res, on=["qid", "doc_id"], how="left")
        mask = both["resolved"].notna()
        both.loc[mask, "relevant"] = both.loc[mask, "resolved"].astype(int)
        both = both.drop(columns="resolved")
    return kappa, both[["qid", "doc_id", "relevant"]], disagree


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("labels_a", type=Path)
    parser.add_argument("labels_b", type=Path)
    parser.add_argument("--resolved", type=Path, help="disagreements.csv with the `resolved` column filled in")
    args = parser.parse_args()
    paths = config.get_paths()
    resolved = pd.read_csv(args.resolved, dtype=str, keep_default_na=False) if args.resolved else None
    kappa, qrels, disagree = merge_labels(read_labels(args.labels_a), read_labels(args.labels_b), resolved)
    qrels.to_csv(paths.qrels_csv, index=False)
    if not args.resolved:
        disagree.to_csv(paths.eval / "disagreements.csv", index=False)
    print(f"Cohen's kappa = {kappa:.3f} over {len(qrels)} pairs; {len(disagree)} disagreements")
    print(f"{int(qrels['relevant'].sum())} relevant pairs -> {paths.qrels_csv}")


if __name__ == "__main__":
    main()
