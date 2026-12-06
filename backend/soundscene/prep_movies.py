"""Phase 2: clean the TMDB movies metadata into processed/movies.parquet."""
from __future__ import annotations

import ast
from pathlib import Path

import pandas as pd

from . import config


def parse_genres(raw: object) -> list[str]:
    """Return the genre names from TMDB's stringified list of dicts; [] on any failure."""
    if not isinstance(raw, str) or not raw.strip():
        return []
    try:
        items = ast.literal_eval(raw)
        return [str(g["name"]) for g in items if isinstance(g, dict) and "name" in g]
    except (ValueError, SyntaxError, TypeError, KeyError):
        return []


def load_raw(path: Path) -> pd.DataFrame:
    """Load movies_metadata.csv, coerce numeric columns, and drop malformed rows."""
    df = pd.read_csv(path, low_memory=False)
    for col in ("id", "vote_count", "popularity"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["id"]).copy()
    df["id"] = df["id"].astype("int64")
    df["vote_count"] = df["vote_count"].fillna(0)
    df["popularity"] = df["popularity"].fillna(0.0)
    df["year"] = pd.to_datetime(df["release_date"], errors="coerce").dt.year.astype("Int64")
    df["overview"] = df["overview"].fillna("").astype(str).str.strip()
    df["title"] = df["title"].fillna("").astype(str).str.strip()
    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Keep movies with enough votes and an overview, one row per TMDB id."""
    kept = df[(df["vote_count"] >= config.MIN_VOTE_COUNT) & (df["overview"] != "")]
    kept = kept.drop_duplicates(subset="id", keep="first").copy()
    out = pd.DataFrame({
        "tmdb_id": kept["id"].astype("int64"),
        "title": kept["title"],
        "year": kept["year"],
        "overview": kept["overview"],
        "genres": kept["genres"].map(parse_genres),
        "popularity": kept["popularity"].astype(float),
        "vote_count": kept["vote_count"].astype("int64"),
    })
    return out.reset_index(drop=True)


def run() -> pd.DataFrame:
    paths = config.get_paths()
    movies = clean(load_raw(paths.movies_csv))
    paths.processed.mkdir(parents=True, exist_ok=True)
    movies.to_parquet(paths.movies_parquet, index=False)
    print(f"[prep_movies] {len(movies):,} movies -> {paths.movies_parquet}")
    return movies


if __name__ == "__main__":
    run()
