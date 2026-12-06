"""Phase 4: greedy MMR re-ranking with an artist cap, and the scene playlist."""
from __future__ import annotations

import math

import numpy as np

from . import config
from .index import Index


def mmr(scores: np.ndarray, vecs: np.ndarray, artists: list[str] | None = None, k: int = config.TOP_K,
        lam: float = config.MMR_LAMBDA, artist_cap: int = config.ARTIST_CAP) -> list[int]:
    """Positions picked by next = argmax lam*s(t) - (1-lam)*max_{t' in P} cos(x_t, x_t').

    At most `artist_cap` items per artist (ignored when artists is None, e.g. movies).
    """
    n = len(scores)
    picked: list[int] = []
    per_artist: dict[str, int] = {}
    max_sim = np.zeros(n)
    available = np.ones(n, dtype=bool)
    while len(picked) < k and available.any():
        mmr_scores = lam * scores - (1 - lam) * max_sim
        mmr_scores[~available] = -np.inf
        best = int(np.argmax(mmr_scores))
        available[best] = False
        if artists is not None:
            artist = artists[best]
            if per_artist.get(artist, 0) >= artist_cap:
                continue
            per_artist[artist] = per_artist.get(artist, 0) + 1
        picked.append(best)
        max_sim = np.maximum(max_sim, vecs @ vecs[best])
    return picked


def scene_order(tmdb_id: int, idx: Index) -> list[dict]:
    """Placements of a movie in scene order.

    Ordered by timestamp_sec when every placement of the film has one; otherwise by
    order_in_movie (the curated CSV row order), so partial timestamps never scramble a film.
    """
    rows = idx.placements[idx.placements["tmdb_id"] == int(tmdb_id)]
    has_all_ts = len(rows) > 0 and rows["timestamp_sec"].notna().all()
    rows = rows.sort_values(["timestamp_sec", "order_in_movie"] if has_all_ts else ["order_in_movie"])
    out = []
    for r in rows.itertuples():
        t = idx.track(r.track_id)
        ts = None if r.timestamp_sec is None or (isinstance(r.timestamp_sec, float) and math.isnan(r.timestamp_sec)) \
            else float(r.timestamp_sec)
        out.append({"track_id": r.track_id, "title": t["title"], "artist": t["artist"],
                    "scene_description": r.scene_description, "timestamp_sec": ts,
                    "order_in_movie": int(r.order_in_movie)})
    return out


def scene_playlist(tmdb_id: int, idx: Index, extra: int = config.PLAYLIST_EXTRA) -> dict:
    """The film's songs in scene order, then up to `extra` MMR-reranked similar tracks from other films."""
    placed = scene_order(tmdb_id, idx)
    placed_ids = {p["track_id"] for p in placed}
    best: dict[str, float] = {}
    for tid in placed_ids:
        for sid, match in idx.similar.get(tid, []):
            if sid not in placed_ids and any(m != int(tmdb_id) for m in idx.track_movies.get(sid, [])):
                best[sid] = max(best.get(sid, 0.0), match)
    ids = sorted(best, key=lambda s: (-best[s], s))
    extras: list[dict] = []
    if ids:
        scores = np.array([best[s] for s in ids])
        scores = scores / scores.max() if scores.max() > 0 else scores
        vecs = np.array([idx.track_vec(s) for s in ids])
        artists = [idx.track(s)["artist"] for s in ids]
        for p in mmr(scores, vecs, artists, k=extra):
            t = idx.track(ids[p])
            movies = [int(m) for m in idx.track_movies.get(ids[p], []) if m != int(tmdb_id)]
            extras.append({"track_id": ids[p], "title": t["title"], "artist": t["artist"],
                           "similarity": round(float(best[ids[p]]), 4),
                           "from_movies": [idx.movie(m)["title"] for m in movies]})
    movie = idx.movie(tmdb_id)
    return {"tmdb_id": int(tmdb_id), "title": movie["title"], "placed": placed, "similar": extras}
