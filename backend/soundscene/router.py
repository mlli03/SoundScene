"""Phase 4: query intent classifier -> media | song | genre | mood | both."""
from __future__ import annotations

from dataclasses import dataclass, field

from . import config
from .index import Index
from .text import normalize

INTENTS = ("media", "song", "genre", "mood", "both")


@dataclass
class Route:
    intent: str
    tags: list[str] = field(default_factory=list)   # vocabulary tags found in the query
    movie_top: float = 0.0
    song_top: float = 0.0
    basis: str = "title"                            # which BM25 scores decided media/song/both


_TAG_FORMS: dict[int, dict[str, str]] = {}


def _tag_forms(idx: Index) -> dict[str, str]:
    """normalized phrase -> tag, e.g. 'hip hop' -> 'hip-hop' (cached per index object)."""
    key = id(idx)
    if key not in _TAG_FORMS:
        _TAG_FORMS[key] = {normalize(t): t for t in idx.tag_vocab if normalize(t)}
    return _TAG_FORMS[key]


def match_tags(query: str, idx: Index) -> list[str]:
    """Vocabulary tags that equal the query or appear in it as whole words, longest first."""
    q = f" {normalize(query)} "
    hits = [tag for form, tag in _tag_forms(idx).items() if f" {form} " in q]
    return sorted(set(hits), key=lambda t: (-len(t), t))


def is_exact_title(query: str, idx: Index) -> bool:
    nq = normalize(query)
    return nq in idx.title_lookup.get("track", set()) or nq in idx.title_lookup.get("movie", set())


def top_scores(query: str, idx: Index) -> tuple[float, float, str]:
    """(movie_top, song_top, basis). Title-only BM25 first; full documents when no title matches.

    Full song documents contain the titles of their movies, so comparing full-document scores
    sends most movie-title queries to "song"/"both". Titles are compared first for that reason.
    """
    movie_top = float(idx.title_scores("movie", query).max(initial=0.0))
    song_top = float(idx.title_scores("track", query).max(initial=0.0))
    if movie_top > 0 or song_top > 0:
        return movie_top, song_top, "title"
    movie_top = float(idx.bm25_scores("movie", query).max(initial=0.0))
    song_top = float(idx.bm25_scores("track", query).max(initial=0.0))
    return movie_top, song_top, "document"


def classify(query: str, idx: Index) -> Route:
    tags = match_tags(query, idx)
    movie_top, song_top, basis = top_scores(query, idx)

    # Tag rule first, unless the query is exactly a known song or movie title ("All Star", "Dark Knight"...).
    if tags and not is_exact_title(query, idx):
        intent = "mood" if any(t in config.MOOD_TAGS for t in tags) else "genre"
        return Route(intent, tags, movie_top, song_top, basis)

    if movie_top > config.ROUTER_RATIO * song_top:
        intent = "media"
    elif song_top > config.ROUTER_RATIO * movie_top:
        intent = "song"
    else:
        intent = "both"
    return Route(intent, tags, movie_top, song_top, basis)
