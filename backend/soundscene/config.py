"""Paths, constants and default weights for SoundScene.

Paths are resolved at call time from the SOUNDSCENE_DATA_DIR environment
variable (default: <repo>/data) so tests and the demo dataset can point the
whole pipeline at another folder.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(REPO_ROOT / ".env")

SEED = 42


@dataclass(frozen=True)
class Paths:
    data: Path

    @property
    def movies_csv(self) -> Path:
        return self.data / "movies_metadata.csv"

    @property
    def raw(self) -> Path:
        return self.data / "raw"

    @property
    def placements_csv(self) -> Path:
        return self.raw / "placements.csv"

    @property
    def shortlist_csv(self) -> Path:
        return self.raw / "movie_shortlist.csv"

    @property
    def eval(self) -> Path:
        return self.data / "eval"

    @property
    def queries_csv(self) -> Path:
        return self.eval / "queries.csv"

    @property
    def qrels_csv(self) -> Path:
        return self.eval / "qrels_manual.csv"

    @property
    def cache(self) -> Path:
        return self.data / "cache" / "lastfm"

    @property
    def processed(self) -> Path:
        return self.data / "processed"

    @property
    def movies_parquet(self) -> Path:
        return self.processed / "movies.parquet"

    @property
    def placements_parquet(self) -> Path:
        return self.processed / "placements.parquet"

    @property
    def track_matches_parquet(self) -> Path:
        """Last.fm track.getInfo results kept between prep_placements and prep_tracks."""
        return self.processed / "track_matches.parquet"

    @property
    def tracks_parquet(self) -> Path:
        return self.processed / "tracks.parquet"

    @property
    def similar_parquet(self) -> Path:
        return self.processed / "similar.parquet"

    @property
    def unmatched_csv(self) -> Path:
        return self.processed / "unmatched_movies.csv"

    @property
    def prep_report(self) -> Path:
        return self.processed / "prep_report.json"

    @property
    def index_pkl(self) -> Path:
        return self.processed / "index.pkl"

    @property
    def weights_json(self) -> Path:
        return self.processed / "weights.json"

    @property
    def results(self) -> Path:
        return Path(os.environ.get("SOUNDSCENE_RESULTS_DIR", REPO_ROOT / "results"))


def get_paths() -> Paths:
    return Paths(Path(os.environ.get("SOUNDSCENE_DATA_DIR", REPO_ROOT / "data")))


def lastfm_api_key() -> str | None:
    key = os.environ.get("LASTFM_API_KEY", "").strip()
    return key or None


# ---------------------------------------------------------------- Movies
MIN_VOTE_COUNT = 50
SHORTLIST_SIZE = 150
SHORTLIST_MIN_YEAR = 1990

# ---------------------------------------------------------------- Placements
# Song titles matching this pattern (case-insensitive) are treated as score cues and dropped.
SCORE_CUE_PATTERN = r"\b(score|cue|untitled|instrumental theme)\b"
MIN_LISTENERS = 1000
MIN_PLACEMENTS_PER_MOVIE = 5

# ---------------------------------------------------------------- Last.fm
LASTFM_URL = "https://ws.audioscrobbler.com/2.0/"
LASTFM_MAX_RPS = 4.0
LASTFM_MAX_RETRIES = 5
MIN_TAG_COUNT = 10
SIMILAR_LIMIT = 50
USER_TOP_TRACKS_LIMIT = 50

# ---------------------------------------------------------------- Tags
TAG_SYNONYMS: dict[str, str] = {
    "hip hop": "hip-hop",
    "hiphop": "hip-hop",
    "rap": "hip-hop",
    "rnb": "rnb",
    "r&b": "rnb",
    "r and b": "rnb",
    "rhythm and blues": "rnb",
    "electronica": "electronic",
    "electro": "electronic",
    "alternative rock": "alternative",
    "alt rock": "alternative",
    "post punk": "post-punk",
    "synth pop": "synthpop",
    "synth-pop": "synthpop",
    "science fiction": "sci-fi",
    "60's": "60s",
    "70's": "70s",
    "80's": "80s",
    "90's": "90s",
    "mellow": "chill",
    "chillout": "chill",
    "chill out": "chill",
    "happy": "happy",
    "feel good": "happy",
    "melancholic": "melancholy",
    "melancholia": "melancholy",
    "love songs": "romantic",
    "love song": "romantic",
}

# Non-descriptive tags that carry no genre or mood information.
STOP_TAGS: frozenset[str] = frozenset({
    "seen live", "favorites", "favorite", "favourites", "favourite", "awesome", "love",
    "my music", "spotify", "beautiful", "cool", "good", "best", "amazing", "albums i own",
    "under 2000 listeners", "all", "music",
})

MOOD_TAGS: frozenset[str] = frozenset({
    "sad", "happy", "chill", "upbeat", "romantic", "dark", "energetic", "melancholy",
    "calm", "relaxing", "uplifting", "angry", "dreamy", "nostalgic", "party", "sexy",
    "epic", "atmospheric", "fun", "groovy", "emotional", "aggressive", "peaceful",
})

# ---------------------------------------------------------------- Indexing
BM25_K1 = 1.2
BM25_B = 0.75

# ---------------------------------------------------------------- Retrieval
ROUTER_RATIO = 1.5
BM25_TOP_N = 50
GRAPH_TOP_N = 5
SIMILAR_TOP_SONGS = 3
TAG_TOP_N = 50
POOL_CAP = 200

# s(q,t) = w1*bm25 + w2*cos(q_tags,x_t) + w3*cos(p_u,x_t) + w4*g(q,t) + w5*pop
WEIGHT_NAMES = ("bm25", "tag", "profile", "graph", "pop")
DEFAULT_WEIGHTS: tuple[float, ...] = (0.35, 0.15, 0.10, 0.30, 0.10)

MMR_LAMBDA = 0.7
ARTIST_CAP = 2
TOP_K = 10
PLAYLIST_EXTRA = 5

CLICK_WEIGHT = 1.0
LIKE_WEIGHT = 2.0
PROFILE_DECAY = 0.8

SEARCH_MODES = ("tfidf", "bm25", "norerank", "full")


def load_weights() -> tuple[float, ...]:
    """Weights from processed/weights.json if tune_weights.py wrote it, else the defaults."""
    path = get_paths().weights_json
    if path.exists():
        data = json.loads(path.read_text())
        return tuple(float(data["weights"][name]) for name in WEIGHT_NAMES)
    return DEFAULT_WEIGHTS
