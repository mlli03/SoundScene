"""Phase 2: build processed/tracks.parquet (tags + popularity) and processed/similar.parquet."""
from __future__ import annotations

import numpy as np
import pandas as pd
from tqdm import tqdm

from . import config
from .lastfm import LastFM, parse_similar, parse_top_tags
from .text import normalize, normalize_tag, track_id


def clean_tags(raw: list[tuple[str, int]], artist_names: set[str]) -> list[str]:
    """Keep tags with count >= MIN_TAG_COUNT, map synonyms, drop non-descriptive and artist-name tags."""
    out: list[str] = []
    for name, count in raw:
        if count < config.MIN_TAG_COUNT:
            continue
        tag = normalize_tag(name)
        if not tag or tag in config.STOP_TAGS or normalize(tag) in artist_names:
            continue
        if tag not in out:
            out.append(tag)
    return out


def minmax_log_pop(values: pd.Series) -> pd.Series:
    """pop = minmax(log1p(x)); all ones when every value is equal."""
    logs = np.log1p(values.astype(float).clip(lower=0))
    lo, hi = logs.min(), logs.max()
    if len(logs) == 0:
        return logs
    if hi <= lo:
        return pd.Series(np.ones(len(logs)), index=values.index)
    return (logs - lo) / (hi - lo)


def build_tracks(matches: pd.DataFrame, client: LastFM) -> pd.DataFrame:
    artist_names = {normalize(a) for a in matches["artist"]}
    tags = []
    for row in tqdm(list(matches.itertuples()), desc="track.getTopTags", disable=len(matches) < 50):
        tags.append(clean_tags(parse_top_tags(client.top_tags(row.artist, row.title)), artist_names))
    out = matches[["track_id", "title", "artist", "listeners", "playcount"]].copy()
    out["tags"] = tags
    out["pop"] = minmax_log_pop(out["listeners"]).astype(float)
    return out.reset_index(drop=True)


def build_similar(tracks: pd.DataFrame, client: LastFM, limit: int = config.SIMILAR_LIMIT) -> pd.DataFrame:
    """track.getSimilar for every catalog track, keeping only similar tracks that are in the catalog."""
    catalog = set(tracks["track_id"])
    rows = []
    for row in tqdm(list(tracks.itertuples()), desc="track.getSimilar", disable=len(tracks) < 50):
        rank = 0
        for title, artist, match in parse_similar(client.similar(row.artist, row.title, limit)):
            sid = track_id(artist, title)
            if sid in catalog and sid != row.track_id:
                rank += 1
                rows.append({"track_id": row.track_id, "similar_id": sid, "match": match, "rank": rank})
    cols = ["track_id", "similar_id", "match", "rank"]
    return pd.DataFrame(rows, columns=cols).drop_duplicates(["track_id", "similar_id"])


def run(client: LastFM | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    paths = config.get_paths()
    client = client or LastFM()
    matches = pd.read_parquet(paths.track_matches_parquet)
    tracks = build_tracks(matches, client)
    tracks.to_parquet(paths.tracks_parquet, index=False)
    print(f"[prep_tracks] {len(tracks)} tracks -> {paths.tracks_parquet}")
    similar = build_similar(tracks, client)
    similar.to_parquet(paths.similar_parquet, index=False)
    print(f"[prep_tracks] {len(similar)} in-catalog similar pairs -> {paths.similar_parquet}")
    return tracks, similar


if __name__ == "__main__":
    run()
