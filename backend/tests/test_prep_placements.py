import json
import shutil

import pandas as pd
import pytest

from soundscene import config, prep_movies, prep_placements
from soundscene.lastfm import LastFM
from soundscene.prep_placements import merge_duplicates, step_drop_cues, step_normalize


def test_demo_report_counts(use_demo):
    report = json.loads((use_demo / "processed" / "prep_report.json").read_text())
    removed = [s["removed"] for s in report["steps"]]
    # normalize, unmatched film, dup + remaster variant, score cue, not-found + low listeners, Baby Driver (3)
    assert removed == [0, 1, 2, 1, 2, 3]
    assert report["final"] == {"placements": 30, "movies": 5, "tracks": 29}


def test_demo_placements_shape(use_demo):
    p = pd.read_parquet(use_demo / "processed" / "placements.parquet")
    assert list(p.columns) == ["tmdb_id", "track_id", "scene_description", "timestamp_sec", "order_in_movie"]
    pulp = p[p.tmdb_id == 680].sort_values("order_in_movie")
    assert list(pulp["order_in_movie"]) == list(range(1, len(pulp) + 1))
    # the remastered duplicate was merged into the original row and its scene text kept
    assert pulp.iloc[0]["scene_description"].count("|") == 1
    # Hooked on a Feeling appears in two films under one track id
    assert p.groupby("track_id")["tmdb_id"].nunique().max() == 2
    unmatched = pd.read_csv(use_demo / "processed" / "unmatched_movies.csv")
    assert list(unmatched["movie_title"]) == ["Not A Real Film"]


def test_cue_filter_and_empty_titles():
    df = step_normalize(pd.DataFrame({
        "movie_title": ["m"] * 4, "song_title": ["Main Title Score", "Cue 3M2", "", "Real Song"],
        "artist": ["a"] * 4,
    }))
    assert list(step_drop_cues(df)["song_title"]) == ["Real Song"]


def test_merge_duplicates_joins_scenes():
    df = pd.DataFrame({
        "k": [1, 1], "scene_description": ["a", "b"], "source_note": ["n", "n"],
        "timestamp": ["", "1:00"], "row_order": [0, 1], "song_title": ["x", "x"],
    })
    out = merge_duplicates(df, ["k"])
    assert out.loc[0, "scene_description"] == "a | b"
    assert out.loc[0, "timestamp"] == "1:00"


def test_runs_on_template_example_rows(tmp_path, monkeypatch):
    """The 3 example rows in data/raw/placements.csv run through without errors (and all drop at step 6)."""
    src = config.REPO_ROOT / "data"
    if not (src / "movies_metadata.csv").exists():
        pytest.skip("movies_metadata.csv not found")
    (tmp_path / "raw").mkdir()
    (tmp_path / "processed").mkdir()
    shutil.copy(src / "raw" / "placements.csv", tmp_path / "raw" / "placements.csv")
    (tmp_path / "movies_metadata.csv").symlink_to(src / "movies_metadata.csv")
    monkeypatch.setenv("SOUNDSCENE_DATA_DIR", str(tmp_path))
    client = LastFM(api_key="", cache_dir=tmp_path / "cache")
    raw = pd.read_csv(tmp_path / "raw" / "placements.csv", dtype=str)
    for song, artist in zip(raw["song_title"], raw["artist"]):
        client.write_cache("track.getInfo", {"artist": artist, "track": song, "autocorrect": 1},
                           {"track": {"name": song, "artist": {"name": artist}, "listeners": "50000", "playcount": "1"}})
    prep_movies.run()
    out = prep_placements.run(client)
    report = json.loads((tmp_path / "processed" / "prep_report.json").read_text())
    assert report["steps"][1]["after"] == 3  # all three example films matched to TMDB
    assert report["steps"][4]["after"] == 3
    assert out.empty  # fewer than 5 placements per film
    assert prep_placements.run(client, min_placements=1).shape[0] == 3
