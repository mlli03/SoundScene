import json
import sys

import pandas as pd
import pytest

from soundscene import config

sys.path.insert(0, str(config.REPO_ROOT / "backend" / "scripts"))

import evaluate  # noqa: E402
import kappa  # noqa: E402
import pool_for_labeling  # noqa: E402
import tune_weights  # noqa: E402


def test_grid_sums_to_one():
    g = tune_weights.grid(0.05, 0.6)
    assert all(abs(sum(w) - 1) < 1e-9 and max(w) <= 0.6 + 1e-9 for w in g)
    assert len(g) == len(set(g))


def test_evaluate_all_modes(use_demo, tmp_path, monkeypatch):
    monkeypatch.setenv("SOUNDSCENE_RESULTS_DIR", str(tmp_path))
    per_query = evaluate.evaluate("test")
    assert set(per_query["mode"]) == set(config.SEARCH_MODES)
    summary = evaluate.summarize(per_query)
    tex = evaluate.latex_body(summary)
    assert tex.count(r"\\") == 4 and "Full + MMR" in tex
    assert per_query["MAP"].between(0, 1).all()


def test_tune_writes_weights(use_demo, monkeypatch):
    results = tune_weights.tune(step=0.25, max_w=0.5)
    assert {"MAP", "nDCG@10"} <= set(results.columns)
    assert results["MAP"].is_monotonic_decreasing or results["MAP"].iloc[0] == results["MAP"].max()


def test_pool_has_no_mode_info(use_demo):
    pool = pool_for_labeling.build_pool(depth=5)
    assert list(pool.columns) == ["qid", "query", "doc_id", "title", "artist", "tags", "relevant"]
    assert not pool.duplicated(["qid", "doc_id"]).any()


def test_kappa_merge_and_resolution():
    a = pd.DataFrame({"qid": ["q"] * 4, "doc_id": list("wxyz"), "relevant": [1, 1, 0, 0]})
    b = pd.DataFrame({"qid": ["q"] * 4, "doc_id": list("wxyz"), "relevant": [1, 0, 1, 0]})
    k, qrels, disagree = kappa.merge_labels(a, b)
    assert k == pytest.approx(0.0)
    assert list(qrels["relevant"]) == [1, 0, 0, 0]
    assert list(disagree["doc_id"]) == ["x", "y"]
    resolved = disagree.assign(resolved=["1", ""])
    _, qrels2, _ = kappa.merge_labels(a, b, resolved)
    assert list(qrels2["relevant"]) == [1, 1, 0, 0]
