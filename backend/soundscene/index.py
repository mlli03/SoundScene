"""Phase 3: BM25 + TF-IDF text indexes and tag vectors, pickled to processed/index.pkl."""
from __future__ import annotations

import pickle
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize as l2_normalize

from . import config
from .prep_tracks import minmax_log_pop
from .text import normalize, normalize_tag, tokenize


def identity_analyzer(tags: list[str]) -> list[str]:
    """Tag lists are already tokens; module-level so the vectorizer pickles."""
    return list(tags)


@dataclass
class Index:
    tracks: pd.DataFrame                 # one row per catalog track, positional
    movies: pd.DataFrame                 # one row per catalog movie (films with placements)
    placements: pd.DataFrame
    track_pos: dict[str, int]
    movie_pos: dict[int, int]
    movie_tracks: dict[int, list[str]]   # tmdb_id -> track ids in scene order
    track_movies: dict[str, list[int]]   # track_id -> tmdb ids
    similar: dict[str, list[tuple[str, float]]]
    bm25_tracks: BM25Okapi
    bm25_movies: BM25Okapi
    tfidf_tracks: TfidfVectorizer
    tfidf_movies: TfidfVectorizer
    tfidf_track_matrix: object
    tfidf_movie_matrix: object
    tag_vectorizer: TfidfVectorizer
    X_tracks: np.ndarray                 # L2-normalized tag vectors, one row per track
    X_movies: np.ndarray                 # genre tag vectors, one row per movie
    tag_vocab: frozenset[str]
    bm25_track_titles: BM25Okapi | None = None   # title + artist only, used by the router
    bm25_movie_titles: BM25Okapi | None = None   # title only, used by the router
    title_lookup: dict[str, set[str]] = field(default_factory=dict)

    # ------------------------------------------------------------ lookups
    @property
    def track_ids(self) -> list[str]:
        return list(self.tracks["track_id"])

    @property
    def movie_ids(self) -> list[int]:
        return [int(x) for x in self.movies["tmdb_id"]]

    def track(self, tid: str) -> pd.Series:
        return self.tracks.iloc[self.track_pos[tid]]

    def movie(self, mid: int) -> pd.Series:
        return self.movies.iloc[self.movie_pos[int(mid)]]

    def track_vec(self, tid: str) -> np.ndarray:
        return self.X_tracks[self.track_pos[tid]]

    def movie_vec(self, mid: int) -> np.ndarray:
        return self.X_movies[self.movie_pos[int(mid)]]

    def tag_vector(self, tags: list[str]) -> np.ndarray:
        """L2-normalized TF-IDF vector for a list of tags (zeros when none are known)."""
        vec = self.tag_vectorizer.transform([tags]).toarray()[0].astype(np.float32)
        norm = np.linalg.norm(vec)
        return vec / norm if norm > 0 else vec

    # ------------------------------------------------------------ text scores
    def bm25_scores(self, kind: str, query: str) -> np.ndarray:
        bm25 = self.bm25_tracks if kind == "track" else self.bm25_movies
        tokens = tokenize(query)
        if not tokens:
            return np.zeros(bm25.corpus_size)
        return np.asarray(bm25.get_scores(tokens), dtype=float)

    def title_scores(self, kind: str, query: str) -> np.ndarray:
        bm25 = self.bm25_track_titles if kind == "track" else self.bm25_movie_titles
        tokens = tokenize(query)
        if bm25 is None or not tokens:
            return np.zeros(len(self.ids(kind)))
        return np.asarray(bm25.get_scores(tokens), dtype=float)

    def tfidf_scores(self, kind: str, query: str) -> np.ndarray:
        vec = self.tfidf_tracks if kind == "track" else self.tfidf_movies
        matrix = self.tfidf_track_matrix if kind == "track" else self.tfidf_movie_matrix
        q = vec.transform([query])
        return np.asarray((matrix @ q.T).toarray()).ravel()

    def ids(self, kind: str) -> list:
        return self.track_ids if kind == "track" else self.movie_ids

    def top(self, kind: str, scores: np.ndarray, n: int) -> list[tuple[object, float]]:
        """Top-n (id, score) pairs with score > 0."""
        ids = self.ids(kind)
        order = np.argsort(-scores, kind="stable")[:n]
        return [(ids[i], float(scores[i])) for i in order if scores[i] > 0]


# ---------------------------------------------------------------- documents
def song_document(track: pd.Series, scenes: list[str], movie_titles: list[str]) -> str:
    return " ".join([track["title"], track["artist"], " ".join(track["tags"]), *scenes, *movie_titles])


def movie_document(movie: pd.Series, song_titles: list[str]) -> str:
    return " ".join([movie["title"], movie["overview"], " ".join(movie["genres"]), *song_titles])


def genre_tags(genres: list[str]) -> list[str]:
    return [normalize_tag(g) for g in genres]


def _tfidf(docs: list[str]) -> tuple[TfidfVectorizer, object]:
    vec = TfidfVectorizer(tokenizer=tokenize, lowercase=False, token_pattern=None)
    return vec, vec.fit_transform(docs)


# ---------------------------------------------------------------- build
def build(tracks: pd.DataFrame, movies: pd.DataFrame, placements: pd.DataFrame,
          similar: pd.DataFrame) -> Index:
    if tracks.empty or placements.empty:
        raise ValueError("No tracks or placements after preprocessing; curate more rows or lower --min-placements.")
    tracks = tracks.reset_index(drop=True).copy()
    tracks["tags"] = tracks["tags"].map(list)
    catalog_movies = sorted(set(placements["tmdb_id"].astype(int)))
    movies = movies[movies["tmdb_id"].isin(catalog_movies)].reset_index(drop=True).copy()
    movies["genres"] = movies["genres"].map(list)
    movies["pop"] = minmax_log_pop(movies["popularity"]).astype(float)

    track_pos = {t: i for i, t in enumerate(tracks["track_id"])}
    movie_pos = {int(m): i for i, m in enumerate(movies["tmdb_id"])}
    placements = placements[placements["tmdb_id"].isin(movie_pos) & placements["track_id"].isin(track_pos)]
    placements = placements.sort_values(["tmdb_id", "order_in_movie"]).reset_index(drop=True)

    movie_tracks: dict[int, list[str]] = {}
    track_movies: dict[str, list[int]] = {}
    track_scenes: dict[str, list[str]] = {}
    for row in placements.itertuples():
        movie_tracks.setdefault(int(row.tmdb_id), []).append(row.track_id)
        track_movies.setdefault(row.track_id, []).append(int(row.tmdb_id))
        track_scenes.setdefault(row.track_id, []).append(row.scene_description or "")

    movie_title = dict(zip(movies["tmdb_id"].astype(int), movies["title"]))
    song_docs = [
        song_document(t, track_scenes.get(t["track_id"], []),
                      [movie_title[m] for m in track_movies.get(t["track_id"], [])])
        for _, t in tracks.iterrows()
    ]
    track_title = dict(zip(tracks["track_id"], tracks["title"]))
    movie_docs = [
        movie_document(m, [track_title[t] for t in movie_tracks.get(int(m["tmdb_id"]), [])])
        for _, m in movies.iterrows()
    ]

    bm25_tracks = BM25Okapi([tokenize(d) for d in song_docs], k1=config.BM25_K1, b=config.BM25_B)
    bm25_movies = BM25Okapi([tokenize(d) for d in movie_docs], k1=config.BM25_K1, b=config.BM25_B)
    bm25_track_titles = BM25Okapi([tokenize(f"{t} {a}") for t, a in zip(tracks["title"], tracks["artist"])],
                                  k1=config.BM25_K1, b=config.BM25_B)
    bm25_movie_titles = BM25Okapi([tokenize(t) for t in movies["title"]], k1=config.BM25_K1, b=config.BM25_B)
    tfidf_tracks, tfidf_track_matrix = _tfidf(song_docs)
    tfidf_movies, tfidf_movie_matrix = _tfidf(movie_docs)

    track_tag_lists = list(tracks["tags"])
    movie_tag_lists = [genre_tags(g) for g in movies["genres"]]
    tag_vectorizer = TfidfVectorizer(analyzer=identity_analyzer)
    tag_vectorizer.fit(track_tag_lists + movie_tag_lists)
    X_tracks = l2_normalize(tag_vectorizer.transform(track_tag_lists)).toarray().astype(np.float32)
    X_movies = l2_normalize(tag_vectorizer.transform(movie_tag_lists)).toarray().astype(np.float32)

    sim_map: dict[str, list[tuple[str, float]]] = {}
    for row in similar.sort_values(["track_id", "rank"]).itertuples():
        if row.track_id in track_pos and row.similar_id in track_pos:
            sim_map.setdefault(row.track_id, []).append((row.similar_id, float(row.match)))

    title_lookup = {
        "track": {normalize(t) for t in tracks["title"]},
        "movie": {normalize(t) for t in movies["title"]},
    }
    return Index(
        tracks=tracks, movies=movies, placements=placements, track_pos=track_pos, movie_pos=movie_pos,
        movie_tracks=movie_tracks, track_movies=track_movies, similar=sim_map,
        bm25_tracks=bm25_tracks, bm25_movies=bm25_movies,
        tfidf_tracks=tfidf_tracks, tfidf_movies=tfidf_movies,
        tfidf_track_matrix=tfidf_track_matrix, tfidf_movie_matrix=tfidf_movie_matrix,
        tag_vectorizer=tag_vectorizer, X_tracks=X_tracks, X_movies=X_movies,
        tag_vocab=frozenset(tag_vectorizer.vocabulary_) | config.MOOD_TAGS,
        bm25_track_titles=bm25_track_titles, bm25_movie_titles=bm25_movie_titles,
        title_lookup=title_lookup,
    )


def run() -> Index | None:
    paths = config.get_paths()
    tracks = pd.read_parquet(paths.tracks_parquet)
    movies = pd.read_parquet(paths.movies_parquet)
    placements = pd.read_parquet(paths.placements_parquet)
    similar = pd.read_parquet(paths.similar_parquet)
    try:
        idx = build(tracks, movies, placements, similar)
    except ValueError as exc:
        print(f"[index] skipped: {exc}")
        return None
    with open(paths.index_pkl, "wb") as f:
        pickle.dump(idx, f)
    load.cache_clear()
    print(f"[index] {len(idx.tracks)} tracks, {len(idx.movies)} movies, "
          f"{len(idx.tag_vocab)} tags -> {paths.index_pkl}")
    return idx


@lru_cache(maxsize=4)
def _load(path: str) -> Index:
    with open(path, "rb") as f:
        return pickle.load(f)


def load(path: Path | None = None) -> Index:
    """Load index.pkl once per path (cached)."""
    return _load(str(path or config.get_paths().index_pkl))


load.cache_clear = _load.cache_clear  # type: ignore[attr-defined]


if __name__ == "__main__":
    run()
