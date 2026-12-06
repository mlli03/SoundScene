"""Phase 2: filter the hand-curated placement records into processed/placements.parquet.

Steps run in the order the report's Table 1 uses; each step logs how many rows it removes.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

import pandas as pd
from tqdm import tqdm

from . import config
from .lastfm import LastFM, parse_track_info
from .text import normalize, parse_timestamp, track_id

RAW_COLUMNS = [
    "movie_title", "release_year", "tmdb_id", "song_title", "artist",
    "scene_description", "timestamp", "source_note",
]


@dataclass
class StepLog:
    steps: list[dict] = field(default_factory=list)

    def record(self, name: str, before: int, after: int) -> None:
        self.steps.append({"step": name, "before": before, "after": after, "removed": before - after})
        print(f"[prep_placements] {name:<38} {before:>6} -> {after:>6}  (removed {before - after})")


def load_raw(path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing = [c for c in RAW_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{path} is missing columns: {missing}")
    df = df[RAW_COLUMNS].copy()
    for col in RAW_COLUMNS:
        df[col] = df[col].astype(str).str.strip()
    df["row_order"] = range(len(df))
    return df


# ---------------------------------------------------------------- step 1
def step_normalize(df: pd.DataFrame) -> pd.DataFrame:
    """Add normalized title/song/artist columns; originals are kept for display."""
    out = df.copy()
    out["norm_movie"] = out["movie_title"].map(normalize)
    out["norm_song"] = out["song_title"].map(normalize)
    out["norm_artist"] = out["artist"].map(normalize)
    return out


# ---------------------------------------------------------------- step 2
def step_match_movies(df: pd.DataFrame, movies: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fill blank tmdb_id by normalized title + year (then year +-1). Returns (matched, unmatched)."""
    mv = movies.assign(norm_title=movies["title"].map(normalize))
    mv = mv.sort_values("vote_count", ascending=False)  # prefer the better-known film on ties
    by_title_year: dict[tuple[str, int], int] = {}
    for row in mv.itertuples():
        if pd.notna(row.year):
            by_title_year.setdefault((row.norm_title, int(row.year)), int(row.tmdb_id))
    known_ids = set(movies["tmdb_id"].astype(int))

    def resolve(row: pd.Series) -> int | None:
        raw_id = row["tmdb_id"]
        if raw_id and raw_id.replace(".0", "").isdigit():
            tid = int(float(raw_id))
            return tid if tid in known_ids else None
        year = int(row["release_year"]) if row["release_year"].isdigit() else None
        if year is None:
            return None
        for y in (year, year - 1, year + 1):
            hit = by_title_year.get((row["norm_movie"], y))
            if hit is not None:
                return hit
        return None

    resolved = df.apply(resolve, axis=1) if len(df) else pd.Series(dtype="object")
    out = df.copy()
    out["tmdb_id"] = resolved
    unmatched = out[out["tmdb_id"].isna()][RAW_COLUMNS[:3]].drop_duplicates()
    matched = out[out["tmdb_id"].notna()].copy()
    matched["tmdb_id"] = matched["tmdb_id"].astype("int64")
    return matched, unmatched


# ---------------------------------------------------------------- step 3
def _join_unique(values: pd.Series) -> str:
    seen: list[str] = []
    for v in values:
        if v and v not in seen:
            seen.append(v)
    return " | ".join(seen)


def _first_nonblank(values: pd.Series) -> str:
    for v in values:
        if v:
            return v
    return ""


def merge_duplicates(df: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """One row per key group: first song/artist/order, joined scene descriptions and notes."""
    if df.empty:
        return df
    agg = {c: "first" for c in df.columns if c not in keys}
    agg.update({
        "scene_description": _join_unique,
        "source_note": _join_unique,
        "timestamp": _first_nonblank,
        "row_order": "min",
    })
    merged = df.sort_values("row_order").groupby(keys, as_index=False, sort=False).agg(agg)
    return merged.sort_values("row_order").reset_index(drop=True)


def step_dedupe(df: pd.DataFrame) -> pd.DataFrame:
    exact = df.drop_duplicates(subset=RAW_COLUMNS)
    return merge_duplicates(exact, ["tmdb_id", "norm_song", "norm_artist"])


# ---------------------------------------------------------------- step 4
def step_drop_cues(df: pd.DataFrame, pattern: str = config.SCORE_CUE_PATTERN) -> pd.DataFrame:
    cue = re.compile(pattern, re.IGNORECASE)
    keep = (df["norm_song"] != "") & ~df["song_title"].map(lambda s: bool(cue.search(s)))
    return df[keep].copy()


# ---------------------------------------------------------------- step 5
def lookup_tracks(df: pd.DataFrame, client: LastFM) -> pd.DataFrame:
    """track.getInfo for each unique (song, artist) pair; one row per pair, None-filled if no match."""
    pairs = df[["song_title", "artist"]].drop_duplicates()
    rows = []
    for song, artist in tqdm(list(pairs.itertuples(index=False)), desc="track.getInfo", disable=len(pairs) < 50):
        info = parse_track_info(client.track_info(artist, song))
        rows.append({"song_title": song, "artist": artist, **(info or {})})
    cols = ["song_title", "artist", "lfm_title", "lfm_artist", "mbid", "listeners", "playcount"]
    return pd.DataFrame(rows, columns=cols)


def step_match_lastfm(df: pd.DataFrame, client: LastFM) -> pd.DataFrame:
    if df.empty:
        return df.assign(lfm_title="", lfm_artist="", mbid="", listeners=0, playcount=0, track_id="")
    info = lookup_tracks(df, client)
    out = df.merge(info, on=["song_title", "artist"], how="left")
    out = out[out["lfm_title"].notna() & (out["lfm_title"] != "")]
    out = out[out["listeners"].fillna(0) >= config.MIN_LISTENERS].copy()
    out["listeners"] = out["listeners"].astype("int64")
    out["playcount"] = out["playcount"].astype("int64")
    out["track_id"] = [track_id(a, t) for a, t in zip(out["lfm_artist"], out["lfm_title"])]
    # Autocorrect can fold two spellings into one track; keep one placement per (movie, track).
    return merge_duplicates(out, ["tmdb_id", "track_id"])


# ---------------------------------------------------------------- step 6
def step_min_per_movie(df: pd.DataFrame, minimum: int = config.MIN_PLACEMENTS_PER_MOVIE) -> pd.DataFrame:
    counts = df.groupby("tmdb_id")["track_id"].transform("count") if len(df) else pd.Series(dtype=int)
    return df[counts >= minimum].copy()


# ---------------------------------------------------------------- outputs
def to_placements(df: pd.DataFrame) -> pd.DataFrame:
    out = df.sort_values(["tmdb_id", "row_order"]).copy()
    out["timestamp_sec"] = out["timestamp"].map(parse_timestamp)
    out["order_in_movie"] = out.groupby("tmdb_id").cumcount() + 1
    cols = ["tmdb_id", "track_id", "scene_description", "timestamp_sec", "order_in_movie"]
    return out[cols].reset_index(drop=True)


def to_track_matches(df: pd.DataFrame) -> pd.DataFrame:
    cols = ["track_id", "lfm_title", "lfm_artist", "mbid", "listeners", "playcount"]
    out = df[cols].drop_duplicates("track_id").rename(columns={"lfm_title": "title", "lfm_artist": "artist"})
    return out.reset_index(drop=True)


def run(client: LastFM | None = None, min_placements: int = config.MIN_PLACEMENTS_PER_MOVIE) -> pd.DataFrame:
    paths = config.get_paths()
    client = client or LastFM()
    movies = pd.read_parquet(paths.movies_parquet)
    log = StepLog()

    df = load_raw(paths.placements_csv)
    n0 = len(df)
    print(f"[prep_placements] raw rows: {n0}")

    df = step_normalize(df)
    log.record("1 normalize text", n0, len(df))

    before = len(df)
    df, unmatched = step_match_movies(df, movies)
    unmatched.to_csv(paths.unmatched_csv, index=False)
    log.record("2 match movies to TMDB", before, len(df))

    before = len(df)
    df = step_dedupe(df)
    log.record("3 drop/merge duplicates", before, len(df))

    before = len(df)
    df = step_drop_cues(df)
    log.record("4 drop empty titles and score cues", before, len(df))

    before = len(df)
    df = step_match_lastfm(df, client)
    log.record(f"5 Last.fm match, listeners >= {config.MIN_LISTENERS}", before, len(df))

    before = len(df)
    df = step_min_per_movie(df, min_placements)
    log.record(f"6 movies with >= {min_placements} placements", before, len(df))

    placements = to_placements(df)
    placements.to_parquet(paths.placements_parquet, index=False)
    to_track_matches(df).to_parquet(paths.track_matches_parquet, index=False)

    report = {
        "raw_rows": n0,
        "steps": log.steps,
        "final": {
            "placements": len(placements),
            "movies": int(placements["tmdb_id"].nunique()),
            "tracks": int(placements["track_id"].nunique()),
        },
        "unmatched_movies": len(unmatched),
        "min_placements_per_movie": min_placements,
    }
    paths.prep_report.write_text(json.dumps(report, indent=2))
    print(f"[prep_placements] {report['final']} -> {paths.placements_parquet}")
    return placements


if __name__ == "__main__":
    run()
