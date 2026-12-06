import itertools

import numpy as np
import pytest

from soundscene import index as index_mod
from soundscene import search
from soundscene.scoring import breakdown, minmax, score


def test_minmax_edges():
    assert list(minmax(np.array([2.0, 2.0]))) == [1.0, 1.0]
    assert list(minmax(np.array([0.0, 0.0]))) == [0.0, 0.0]


@pytest.fixture()
def idx(use_demo):
    return index_mod.load()


@pytest.mark.parametrize("query", ["Pulp Fiction", "Hooked on a Feeling", "soul", "sad", "prison"])
def test_scores_in_unit_interval_when_weights_sum_to_one(idx, query):
    from soundscene.profile import get_profile
    get_profile("score-test").add(idx.track_ids[0], "like")
    prep = search.prepare(query, idx, session_id="score-test")
    rng = np.random.default_rng(42)
    for _ in range(20):
        w = rng.dirichlet(np.ones(5))
        for feats in prep.feats.values():
            assert ((feats >= 0) & (feats <= 1)).all()
            s = score(feats, tuple(w))
            assert ((s >= -1e-9) & (s <= 1 + 1e-9)).all()


def test_breakdown_sums_to_score():
    row = np.array([0.5, 0.2, 0.0, 1.0, 0.3])
    w = (0.35, 0.15, 0.10, 0.30, 0.10)
    b = breakdown(row, w)
    assert abs(sum(v["contribution"] for v in b.values()) - float(score(row[None, :], w)[0])) < 1e-3
