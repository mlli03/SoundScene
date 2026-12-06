import pandas as pd

from soundscene.prep_tracks import clean_tags, minmax_log_pop


def test_clean_tags():
    raw = [("Hip Hop", 100), ("rap", 90), ("seen live", 80), ("Some Artist", 70), ("rock", 5), ("Chillout", 50)]
    assert clean_tags(raw, {"some artist"}) == ["hip-hop", "chill"]


def test_minmax_log_pop():
    pop = minmax_log_pop(pd.Series([1000, 10_000, 1_000_000]))
    assert pop.iloc[0] == 0 and pop.iloc[-1] == 1 and 0 < pop.iloc[1] < 1


def test_demo_tracks_and_similar(use_demo):
    tracks = pd.read_parquet(use_demo / "processed" / "tracks.parquet")
    assert list(tracks.columns) == ["track_id", "title", "artist", "listeners", "playcount", "tags", "pop"]
    bowie = tracks[tracks.artist == "David Bowie"].iloc[0]
    assert "david bowie" not in list(bowie["tags"])
    assert tracks["pop"].between(0, 1).all()
    sim = pd.read_parquet(use_demo / "processed" / "similar.parquet")
    assert set(sim["similar_id"]) <= set(tracks["track_id"])
    assert (sim["track_id"] != sim["similar_id"]).all()
