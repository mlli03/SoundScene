"""Orchestrates routing -> candidates -> scoring -> MMR. One code path for every evaluation mode.

modes:
  tfidf     rank the whole index of the intent's result kind by TF-IDF cosine
  bm25      rank the whole index of the intent's result kind by BM25
  norerank  candidates + weighted scoring, top k by score
  full      candidates + weighted scoring + MMR re-ranking with the artist cap
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import candidates as cand_mod
from . import config, profile, rerank, router, scoring
from .index import Index, load


@dataclass
class Prepared:
    """Everything about a query that does not depend on the weights (lets tune_weights reuse it)."""
    query: str
    intent: str
    tags: list[str]
    q_tags: np.ndarray
    p_u: np.ndarray
    cands: dict[str, list[cand_mod.Candidate]] = field(default_factory=dict)
    feats: dict[str, np.ndarray] = field(default_factory=dict)
    route: router.Route | None = None
    _mmr_inputs: dict = field(default_factory=dict)   # kind -> (vecs, artists), filled on first use


def prepare(query: str, idx: Index, session_id: str | None = None, with_candidates: bool = True) -> Prepared:
    route = router.classify(query, idx)
    q_tags = idx.tag_vector(route.tags)
    p_u = profile.get_profile(session_id).vector(idx)
    prep = Prepared(query, route.intent, route.tags, q_tags, p_u, route=route)
    if with_candidates:
        prep.cands = cand_mod.generate(query, route.intent, idx, q_tags)
        prep.feats = {kind: scoring.features(c, kind, query, idx, q_tags, p_u) for kind, c in prep.cands.items()}
    return prep


def rank(prep: Prepared, kind: str, idx: Index, mode: str = "full", k: int = config.TOP_K,
         weights: tuple[float, ...] | None = None) -> list[dict]:
    """Ranked hits for one result kind: [{id, score, breakdown, sources}]."""
    if kind not in cand_mod.kinds_for_intent(prep.intent):
        return []
    if mode in ("tfidf", "bm25"):
        scores = idx.tfidf_scores(kind, prep.query) if mode == "tfidf" else idx.bm25_scores(kind, prep.query)
        return [{"id": i, "score": round(s, 4), "breakdown": {mode: {"value": round(s, 4)}}, "sources": [mode]}
                for i, s in idx.top(kind, scores, k)]

    weights = tuple(weights or config.load_weights())
    cands, feats = prep.cands.get(kind, []), prep.feats.get(kind, np.zeros((0, 5)))
    if not cands:
        return []
    scores = scoring.score(feats, weights)
    if mode == "norerank":
        order = list(np.argsort(-scores, kind="stable")[:k])
    elif mode == "full":
        if kind not in prep._mmr_inputs:
            vecs = scoring.item_vectors(kind, [c.id for c in cands], idx)
            artists = [idx.track(c.id)["artist"] for c in cands] if kind == "track" else None
            prep._mmr_inputs[kind] = (vecs, artists)
        vecs, artists = prep._mmr_inputs[kind]
        order = rerank.mmr(scores, vecs, artists, k=k)
    else:
        raise ValueError(f"unknown mode {mode!r}; expected one of {config.SEARCH_MODES}")
    return [{"id": cands[i].id, "score": round(float(scores[i]), 4),
             "breakdown": scoring.breakdown(feats[i], weights),
             "sources": sorted(cands[i].sources)} for i in order]


# ---------------------------------------------------------------- serialization
def track_payload(tid: str, idx: Index) -> dict:
    t = idx.track(tid)
    movies = []
    for row in idx.placements[idx.placements["track_id"] == tid].itertuples():
        m = idx.movie(row.tmdb_id)
        movies.append({"tmdb_id": int(row.tmdb_id), "title": m["title"],
                       "year": None if m["year"] is None or m["year"] != m["year"] else int(m["year"]),
                       "scene_description": row.scene_description,
                       "timestamp_sec": None if row.timestamp_sec != row.timestamp_sec else row.timestamp_sec})
    return {"kind": "track", "id": tid, "title": t["title"], "artist": t["artist"], "tags": list(t["tags"]),
            "listeners": int(t["listeners"]), "pop": round(float(t["pop"]), 4), "movies": movies}


def movie_payload(mid: int, idx: Index) -> dict:
    m = idx.movie(mid)
    year = m["year"]
    return {"kind": "movie", "id": int(mid), "title": m["title"],
            "year": None if year is None or year != year else int(year),
            "genres": list(m["genres"]), "overview": m["overview"],
            "placements": rerank.scene_order(int(mid), idx)}


def search(query: str, session_id: str | None = None, k: int = config.TOP_K, mode: str = "full",
           idx: Index | None = None, weights: tuple[float, ...] | None = None) -> dict:
    if mode not in config.SEARCH_MODES:
        raise ValueError(f"unknown mode {mode!r}; expected one of {config.SEARCH_MODES}")
    idx = idx or load()
    prep = prepare(query, idx, session_id, with_candidates=mode in ("norerank", "full"))
    out: dict = {"query": query, "intent": prep.intent, "tags": prep.tags, "mode": mode,
                 "tracks": [], "movies": []}
    for kind, key, payload in (("track", "tracks", track_payload), ("movie", "movies", movie_payload)):
        for hit in rank(prep, kind, idx, mode, k, weights):
            out[key].append({**payload(hit["id"], idx), "score": hit["score"],
                             "breakdown": hit["breakdown"], "sources": hit["sources"]})
    return out
