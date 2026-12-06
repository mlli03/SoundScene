import pytest

from soundscene import index as index_mod
from soundscene.profile import get_profile
from soundscene.search import search


@pytest.fixture()
def idx(use_demo):
    return index_mod.load()


@pytest.mark.parametrize("mode", ["tfidf", "bm25", "norerank", "full"])
def test_all_modes_same_code_path(idx, mode):
    res = search("Pulp Fiction", mode=mode, idx=idx)
    assert res["intent"] == "media" and res["movies"] == []
    titles = {r["title"] for r in res["tracks"]}
    assert "Son of a Preacher Man" in titles
    assert all("breakdown" in r and "sources" in r for r in res["tracks"])


def test_song_query_returns_movies_with_placements(idx):
    res = search("Hooked on a Feeling", idx=idx)
    assert res["intent"] == "song"
    assert {m["title"] for m in res["movies"]} >= {"Guardians of the Galaxy", "Reservoir Dogs"}
    assert all(m["placements"] for m in res["movies"])


def test_full_mode_artist_cap(idx):
    res = search("Shrek", idx=idx, k=10)
    artists = [r["artist"] for r in res["tracks"]]
    assert max(artists.count(a) for a in artists) <= 2


def test_profile_changes_scores(idx):
    before = search("upbeat", idx=idx, session_id="s-prof")
    tid = idx.tracks.loc[idx.tracks["title"] == "All Star", "track_id"].iloc[0]
    get_profile("s-prof").add(tid, "like")
    after = search("upbeat", idx=idx, session_id="s-prof")
    assert any(r["breakdown"]["profile"]["value"] > 0 for r in after["tracks"])
    assert all(r["breakdown"]["profile"]["value"] == 0 for r in before["tracks"])


def test_bad_mode(idx):
    with pytest.raises(ValueError):
        search("x", mode="nope", idx=idx)
