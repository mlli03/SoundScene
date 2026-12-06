import math

import numpy as np
import pytest

from soundscene.metrics import average_precision, diversity, ndcg_at, precision_at, reciprocal_rank


def test_precision_and_rr():
    ranked = ["a", "x", "b", "y", "z"]
    rel = {"a", "b", "c"}
    assert precision_at(ranked, rel, 5) == pytest.approx(0.4)
    assert precision_at(ranked, rel, 10) == pytest.approx(0.2)
    assert reciprocal_rank(["x", "a"], rel) == 0.5
    assert reciprocal_rank(["x"], rel) == 0.0


def test_average_precision_normalized_by_min_rel_10():
    # hits at 1 and 3: (1/1 + 2/3) / min(3, 10)
    assert average_precision(["a", "x", "b"], {"a", "b", "c"}) == pytest.approx((1 + 2 / 3) / 3)
    many = {f"r{i}" for i in range(20)}
    assert average_precision([f"r{i}" for i in range(10)], many) == pytest.approx(1.0)


def test_ndcg_binary():
    assert ndcg_at(["a", "b"], {"a", "b"}) == pytest.approx(1.0)
    expected = (1 / math.log2(3)) / (1 + 1 / math.log2(3))
    assert ndcg_at(["x", "a"], {"a", "b"}) == pytest.approx(expected)


def test_diversity():
    assert diversity(np.eye(3)) == pytest.approx(1.0)
    assert diversity(np.array([[1.0, 0], [1.0, 0]])) == pytest.approx(0.0)
    assert math.isnan(diversity(np.array([[1.0, 0]])))
