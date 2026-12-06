"""Phase 6: ranking metrics (binary relevance) and the evaluation loop shared by evaluate.py and tune_weights.py."""
from __future__ import annotations

import math
from itertools import combinations

import numpy as np
import pandas as pd

from .index import Index

METRICS = ("P@5", "P@10", "MAP", "MRR", "nDCG@10", "Diversity")
RESULT_KIND = {"media2song": "track", "song2media": "movie", "genre": "track", "mood": "track"}


def precision_at(ranked: list, relevant: set, k: int) -> float:
    return sum(1 for d in ranked[:k] if d in relevant) / k


def average_precision(ranked: list, relevant: set, k: int = 10) -> float:
    """AP over the top k, normalized by min(|relevant|, k)."""
    if not relevant:
        return 0.0
    hits, total = 0, 0.0
    for i, d in enumerate(ranked[:k], start=1):
        if d in relevant:
            hits += 1
            total += hits / i
    return total / min(len(relevant), k)


def reciprocal_rank(ranked: list, relevant: set) -> float:
    for i, d in enumerate(ranked, start=1):
        if d in relevant:
            return 1.0 / i
    return 0.0


def ndcg_at(ranked: list, relevant: set, k: int = 10) -> float:
    dcg = sum(1.0 / math.log2(i + 1) for i, d in enumerate(ranked[:k], start=1) if d in relevant)
    ideal = sum(1.0 / math.log2(i + 1) for i in range(1, min(len(relevant), k) + 1))
    return dcg / ideal if ideal > 0 else 0.0


def diversity(vectors: np.ndarray) -> float:
    """Mean pairwise (1 - cos) of the tag vectors in a result list; NaN with fewer than 2 items."""
    if len(vectors) < 2:
        return float("nan")
    norms = np.linalg.norm(vectors, axis=1)
    vals = []
    for i, j in combinations(range(len(vectors)), 2):
        denom = norms[i] * norms[j]
        cos = float(vectors[i] @ vectors[j] / denom) if denom > 0 else 0.0
        vals.append(1.0 - cos)
    return float(np.mean(vals))


def all_metrics(ranked: list, relevant: set, vectors: np.ndarray) -> dict[str, float]:
    return {
        "P@5": precision_at(ranked, relevant, 5),
        "P@10": precision_at(ranked, relevant, 10),
        "MAP": average_precision(ranked, relevant, 10),
        "MRR": reciprocal_rank(ranked[:10], relevant),
        "nDCG@10": ndcg_at(ranked, relevant, 10),
        "Diversity": diversity(vectors),
    }


# ---------------------------------------------------------------- relevance
def relevant_set(row: pd.Series, idx: Index, qrels: pd.DataFrame) -> set:
    qtype = row["type"]
    target = str(row.get("target_id", "") or "").strip()
    if qtype == "media2song":
        return set(idx.movie_tracks.get(int(float(target)), [])) if target else set()
    if qtype == "song2media":
        return set(idx.track_movies.get(target, []))
    labels = qrels[(qrels["qid"].astype(str) == str(row["qid"])) & (qrels["relevant"].astype(int) == 1)]
    return set(labels["doc_id"].astype(str))


def load_queries(path, split: str | None) -> pd.DataFrame:
    q = pd.read_csv(path, dtype=str, keep_default_na=False)
    bad = set(q["type"]) - set(RESULT_KIND)
    if bad:
        raise ValueError(f"unknown query types in {path}: {bad}")
    return q[q["split"] == split].reset_index(drop=True) if split else q


def ranked_ids(response_hits: list[dict], kind: str) -> list:
    return [h["id"] if kind == "track" else int(h["id"]) for h in response_hits]


def vectors_for(ids: list, kind: str, idx: Index) -> np.ndarray:
    if not ids:
        return np.zeros((0, idx.X_tracks.shape[1]))
    return np.array([idx.track_vec(i) if kind == "track" else idx.movie_vec(i) for i in ids])
