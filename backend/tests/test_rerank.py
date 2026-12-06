import numpy as np
import pytest

from soundscene import index as index_mod
from soundscene.rerank import mmr, scene_playlist


def test_mmr_respects_artist_cap():
    scores = np.array([0.9, 0.85, 0.8, 0.7, 0.6, 0.5])
    vecs = np.eye(6)
    artists = ["A", "A", "A", "B", "A", "C"]
    picked = mmr(scores, vecs, artists, k=5)
    assert [artists[i] for i in picked].count("A") == 2
    assert picked == [0, 1, 3, 5]  # third and fourth "A" skipped; only 4 items available


def test_mmr_promotes_diversity():
    scores = np.array([1.0, 0.99, 0.6])
    vecs = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    assert mmr(scores, vecs, None, k=2, lam=0.7) == [0, 2]


@pytest.fixture()
def idx(use_demo):
    return index_mod.load()


def test_scene_playlist_order_and_extras(idx):
    pl = scene_playlist(680, idx)
    ts = [p["timestamp_sec"] for p in pl["placed"]]
    assert ts == sorted(ts)
    assert {p["track_id"] for p in pl["placed"]} == set(idx.movie_tracks[680])
    assert 0 < len(pl["similar"]) <= 5
    placed = {p["track_id"] for p in pl["placed"]}
    assert not placed & {s["track_id"] for s in pl["similar"]}
    artists = [s["artist"] for s in pl["similar"]]
    assert max(artists.count(a) for a in artists) <= 2
