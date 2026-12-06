import numpy as np
import pytest

from soundscene import index as index_mod


@pytest.fixture()
def idx(use_demo):
    return index_mod.load()


@pytest.mark.parametrize("title", ["Son of a Preacher Man", "Stuck in the Middle with You", "Cherry Bomb", "Coconut"])
def test_exact_song_title_ranks_first(idx, title):
    top_id, _ = idx.top("track", idx.bm25_scores("track", title), 1)[0]
    assert idx.track(top_id)["title"] == title


@pytest.mark.parametrize("title", ["Pulp Fiction", "Shrek", "Forrest Gump", "Reservoir Dogs", "Guardians of the Galaxy"])
def test_exact_movie_title_ranks_first(idx, title):
    top_id, _ = idx.top("movie", idx.bm25_scores("movie", title), 1)[0]
    assert idx.movie(top_id)["title"] == title


def test_tag_vectors_are_unit_length(idx):
    norms = np.linalg.norm(idx.X_tracks, axis=1)
    assert np.allclose(norms[norms > 0], 1.0, atol=1e-5)
    assert idx.X_movies.shape[1] == idx.X_tracks.shape[1]


def test_catalog_is_movies_with_placements(idx):
    assert set(idx.movie_ids) == set(idx.movie_tracks)
    assert "soul" in idx.tag_vocab and "sad" in idx.tag_vocab


def test_tfidf_baseline_scores(idx):
    scores = idx.tfidf_scores("track", "Hallelujah")
    assert idx.track(idx.track_ids[int(np.argmax(scores))])["title"] == "Hallelujah"
