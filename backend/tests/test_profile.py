import numpy as np
import pytest

from soundscene import index as index_mod
from soundscene.lastfm import LastFM
from soundscene.profile import SessionProfile, from_lastfm_user


def test_decay_and_weights():
    p = SessionProfile()
    p.add("a", "click")
    p.add("b", "like")
    p.add("c", "click")
    assert p.interactions == [("a", pytest.approx(0.64)), ("b", pytest.approx(1.6)), ("c", 1.0)]
    with pytest.raises(ValueError):
        p.add("d", "share")


@pytest.fixture()
def idx(use_demo):
    return index_mod.load()


def test_vector_is_unit_or_zero(idx):
    assert not SessionProfile().vector(idx).any()
    p = SessionProfile()
    p.add(idx.track_ids[0], "like")
    assert np.isclose(np.linalg.norm(p.vector(idx)), 1.0, atol=1e-5)


def test_from_lastfm_user_keeps_catalog_tracks(idx, use_demo):
    client = LastFM(api_key="", cache_dir=use_demo / "cache" / "lastfm")
    profile, found = from_lastfm_user("demo_user", idx, client)
    assert len(found) == 3  # the 4th top track is not in the catalog
    assert np.linalg.norm(profile.vector(idx)) > 0
