"""Phase 4: s(q,t) = w1*bm25_norm + w2*cos(q_tags,x_t) + w3*cos(p_u,x_t) + w4*g(q,t) + w5*pop."""
from __future__ import annotations

import numpy as np

from . import config
from .candidates import Candidate
from .index import Index

FEATURES = config.WEIGHT_NAMES  # ("bm25", "tag", "profile", "graph", "pop")


def minmax(values: np.ndarray) -> np.ndarray:
    if values.size == 0:
        return values
    lo, hi = float(values.min()), float(values.max())
    if hi <= lo:
        return np.ones_like(values) if hi > 0 else np.zeros_like(values)
    return (values - lo) / (hi - lo)


def item_vectors(kind: str, ids: list, idx: Index) -> np.ndarray:
    if kind == "track":
        return np.array([idx.track_vec(i) for i in ids]).reshape(len(ids), -1)
    return np.array([idx.movie_vec(i) for i in ids]).reshape(len(ids), -1)


def features(cands: list[Candidate], kind: str, query: str, idx: Index,
             q_tags: np.ndarray, p_u: np.ndarray) -> np.ndarray:
    """(n, 5) feature matrix in [0,1], columns in FEATURES order. Independent of the weights."""
    n = len(cands)
    if n == 0:
        return np.zeros((0, len(FEATURES)))
    ids = [c.id for c in cands]
    pos = [idx.track_pos[i] if kind == "track" else idx.movie_pos[int(i)] for i in ids]

    bm25_all = idx.bm25_scores(kind, query)
    bm25 = minmax(bm25_all[pos].astype(float))  # computed for every candidate, BM25-sourced or not

    vecs = item_vectors(kind, ids, idx)
    tag = np.clip(vecs @ q_tags, 0, 1) if q_tags.any() else np.zeros(n)
    prof = np.clip(vecs @ p_u, 0, 1) if p_u.any() else np.zeros(n)

    sim_raw = np.array([c.source_scores.get("similar", 0.0) for c in cands])
    sim_norm = sim_raw / sim_raw.max() if sim_raw.max() > 0 else sim_raw
    graph = np.array([1.0 if "graph" in c.sources else s for c, s in zip(cands, sim_norm)])

    pop_col = idx.tracks["pop"] if kind == "track" else idx.movies["pop"]
    pop = pop_col.to_numpy(dtype=float)[pos]

    return np.column_stack([bm25, tag, prof, graph, pop]).astype(float)


def score(feats: np.ndarray, weights: tuple[float, ...]) -> np.ndarray:
    return feats @ np.asarray(weights, dtype=float) if len(feats) else np.zeros(0)


def breakdown(row: np.ndarray, weights: tuple[float, ...]) -> dict[str, dict[str, float]]:
    """Per-term contribution, for the "Why this result?" hover."""
    return {
        name: {"value": round(float(v), 4), "weight": float(w), "contribution": round(float(v * w), 4)}
        for name, v, w in zip(FEATURES, row, weights)
    }
