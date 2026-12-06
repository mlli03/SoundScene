"""Phase 4: candidate generation from four sources, merged into one pool per result kind."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import config
from .index import Index

SOURCES = ("bm25", "graph", "similar", "tag")
Ranked = list[tuple[object, float]]  # (id, source score), best first


@dataclass
class Candidate:
    id: object
    kind: str                                    # "track" | "movie"
    sources: set[str] = field(default_factory=set)
    source_ranks: dict[str, int] = field(default_factory=dict)    # 1-based rank in each source
    source_scores: dict[str, float] = field(default_factory=dict)


def kinds_for_intent(intent: str) -> tuple[str, ...]:
    return {"media": ("track",), "song": ("movie",), "genre": ("track",),
            "mood": ("track",), "both": ("track", "movie")}[intent]


# ---------------------------------------------------------------- sources
def bm25_source(query: str, idx: Index) -> dict[str, Ranked]:
    return {
        "track": idx.top("track", idx.bm25_scores("track", query), config.BM25_TOP_N),
        "movie": idx.top("movie", idx.bm25_scores("movie", query), config.BM25_TOP_N),
    }


def graph_source(bm25: dict[str, Ranked], idx: Index) -> dict[str, Ranked]:
    """Songs of the top matched movies; movies of the top matched songs."""
    tracks: Ranked = []
    for mid, _ in bm25["movie"][: config.GRAPH_TOP_N]:
        tracks.extend((tid, 1.0) for tid in idx.movie_tracks.get(int(mid), []))
    movies: Ranked = []
    for tid, _ in bm25["track"][: config.GRAPH_TOP_N]:
        movies.extend((mid, 1.0) for mid in idx.track_movies.get(tid, []))
    return {"track": _dedupe(tracks), "movie": _dedupe(movies)}


def similar_source(bm25: dict[str, Ranked], idx: Index) -> Ranked:
    """Precomputed Last.fm track.getSimilar neighbours of the top matched songs (best match kept)."""
    best: dict[str, float] = {}
    for tid, _ in bm25["track"][: config.SIMILAR_TOP_SONGS]:
        for sid, match in idx.similar.get(tid, []):
            best[sid] = max(best.get(sid, 0.0), match)
    return sorted(best.items(), key=lambda kv: (-kv[1], kv[0]))


def tag_source(q_tags: np.ndarray, idx: Index) -> Ranked:
    if not q_tags.any():
        return []
    sims = idx.X_tracks @ q_tags
    return idx.top("track", sims, config.TAG_TOP_N)


def _dedupe(ranked: Ranked) -> Ranked:
    seen: set = set()
    out: Ranked = []
    for item_id, score in ranked:
        if item_id not in seen:
            seen.add(item_id)
            out.append((item_id, score))
    return out


# ---------------------------------------------------------------- merge
def merge(kind: str, lists: dict[str, Ranked], cap: int = config.POOL_CAP) -> list[Candidate]:
    """Union by id with sources/ranks unioned; round-robin across sources when the pool exceeds cap."""
    info: dict[object, Candidate] = {}
    for source, ranked in lists.items():
        for rank, (item_id, score) in enumerate(ranked, start=1):
            cand = info.setdefault(item_id, Candidate(item_id, kind))
            cand.sources.add(source)
            if source not in cand.source_ranks:
                cand.source_ranks[source] = rank
                cand.source_scores[source] = float(score)

    if len(info) <= cap:
        order: list = []
        for ranked in lists.values():
            order.extend(i for i, _ in ranked)
        return [info[i] for i in dict.fromkeys(order)]

    picked: dict[object, None] = {}
    cursors = {s: 0 for s in lists}
    while len(picked) < cap and any(cursors[s] < len(lists[s]) for s in lists):
        for source, ranked in lists.items():
            while cursors[source] < len(ranked) and ranked[cursors[source]][0] in picked:
                cursors[source] += 1
            if cursors[source] < len(ranked) and len(picked) < cap:
                picked[ranked[cursors[source]][0]] = None
                cursors[source] += 1
    return [info[i] for i in picked]


def generate(query: str, intent: str, idx: Index, q_tags: np.ndarray) -> dict[str, list[Candidate]]:
    """Candidates per kind for this intent: {"track": [...], "movie": [...]} (unused kinds are empty)."""
    bm25 = bm25_source(query, idx)
    graph = graph_source(bm25, idx)
    per_kind: dict[str, dict[str, Ranked]] = {
        "track": {"bm25": bm25["track"], "graph": graph["track"], "similar": similar_source(bm25, idx)},
        "movie": {"bm25": bm25["movie"], "graph": graph["movie"]},
    }
    if intent in ("genre", "mood"):
        per_kind["track"]["tag"] = tag_source(q_tags, idx)
    wanted = kinds_for_intent(intent)
    return {kind: (merge(kind, per_kind[kind]) if kind in wanted else []) for kind in ("track", "movie")}
