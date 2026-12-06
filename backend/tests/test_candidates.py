import numpy as np
import pytest

from soundscene import index as index_mod
from soundscene.candidates import generate, merge


def test_merge_dedupes_and_unions_sources():
    lists = {"bm25": [("a", 3.0), ("b", 2.0)], "graph": [("b", 1.0), ("c", 1.0)], "similar": [("a", 0.4)]}
    pool = merge("track", lists)
    assert [c.id for c in pool] == ["a", "b", "c"]
    a = pool[0]
    assert a.sources == {"bm25", "similar"}
    assert a.source_ranks == {"bm25": 1, "similar": 1}
    assert pool[1].source_ranks == {"bm25": 2, "graph": 1}


def test_merge_round_robin_cap():
    lists = {"bm25": [(f"b{i}", 1.0) for i in range(150)], "tag": [(f"t{i}", 1.0) for i in range(150)]}
    pool = merge("track", lists, cap=200)
    ids = [c.id for c in pool]
    assert len(ids) == 200 and len(set(ids)) == 200
    assert sum(i.startswith("b") for i in ids) == 100  # filled evenly from both sources
    assert ids[:4] == ["b0", "t0", "b1", "t1"]


@pytest.fixture()
def idx(use_demo):
    return index_mod.load()


def test_media_query_returns_the_films_songs_via_graph(idx):
    cands = generate("Pulp Fiction", "media", idx, np.zeros(idx.X_tracks.shape[1]))
    assert cands["movie"] == []
    graph_ids = {c.id for c in cands["track"] if "graph" in c.sources}
    assert set(idx.movie_tracks[680]) <= graph_ids


def test_song_query_returns_movies(idx):
    cands = generate("Hooked on a Feeling", "song", idx, np.zeros(idx.X_tracks.shape[1]))
    assert cands["track"] == []
    assert {118340, 500} <= {c.id for c in cands["movie"] if "graph" in c.sources}


def test_tag_source_for_genre(idx):
    q = idx.tag_vector(["soul"])
    cands = generate("soul", "genre", idx, q)
    assert any("tag" in c.sources for c in cands["track"])
