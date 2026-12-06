"""Phase 6: run all four modes on the test queries and write results/results.csv + results_table.tex.

    python scripts/evaluate.py                 # split=test
    python scripts/evaluate.py --split dev
"""
from __future__ import annotations

import argparse

import _bootstrap  # noqa: F401
import numpy as np
import pandas as pd

from soundscene import config
from soundscene.index import load
from soundscene.metrics import METRICS, RESULT_KIND, all_metrics, load_queries, ranked_ids, relevant_set, vectors_for
from soundscene.search import search

EXPECTED_TEST_QUERIES = 40
MODE_LABEL = {"tfidf": "TF-IDF", "bm25": "BM25", "norerank": "Full (no rerank)", "full": "Full + MMR"}


def evaluate(split: str = "test", modes=config.SEARCH_MODES, weights=None) -> pd.DataFrame:
    paths = config.get_paths()
    idx = load()
    queries = load_queries(paths.queries_csv, split)
    qrels = pd.read_csv(paths.qrels_csv, dtype=str) if paths.qrels_csv.exists() else pd.DataFrame(
        columns=["qid", "doc_id", "relevant"])
    rows = []
    for _, q in queries.iterrows():
        relevant = relevant_set(q, idx, qrels)
        if not relevant:
            print(f"  ! {q['qid']} ({q['type']}) has no relevant documents in the catalog; skipped")
            continue
        kind = RESULT_KIND[q["type"]]
        for mode in modes:
            res = search(q["query"], k=config.TOP_K, mode=mode, idx=idx, weights=weights)
            ranked = ranked_ids(res["tracks" if kind == "track" else "movies"], kind)
            m = all_metrics(ranked, relevant, vectors_for(ranked, kind, idx))
            rows.append({"qid": q["qid"], "type": q["type"], "mode": mode, "intent": res["intent"],
                         "n_relevant": len(relevant), "n_returned": len(ranked), **m})
    return pd.DataFrame(rows)


def summarize(per_query: pd.DataFrame) -> pd.DataFrame:
    overall = per_query.groupby("mode")[list(METRICS)].mean().assign(type="all")
    overall["n"] = per_query.groupby("mode").size()
    by_type = per_query.groupby(["mode", "type"])[list(METRICS)].mean().reset_index("type")
    by_type["n"] = per_query.groupby(["mode", "type"]).size().values
    table = pd.concat([overall, by_type]).reset_index()
    order = {m: i for i, m in enumerate(config.SEARCH_MODES)}
    return table.sort_values(["type", "mode"], key=lambda c: c.map(order) if c.name == "mode" else c)


def latex_body(summary: pd.DataFrame) -> str:
    """Tabular body rows for Table 2: Method & P@5 & P@10 & MAP & MRR & nDCG@10 & Diversity \\\\"""
    overall = summary[summary["type"] == "all"].set_index("mode")
    lines = []
    for mode in config.SEARCH_MODES:
        if mode not in overall.index:
            continue
        vals = overall.loc[mode, list(METRICS)]
        best = {m: summary[summary["type"] == "all"][m].max() for m in METRICS}
        cells = [f"\\textbf{{{v:.3f}}}" if np.isclose(v, best[m]) else f"{v:.3f}" for m, v in vals.items()]
        lines.append(f"{MODE_LABEL[mode]} & " + " & ".join(cells) + r" \\")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="test", choices=["dev", "test"])
    args = parser.parse_args()

    per_query = evaluate(args.split)
    if per_query.empty:
        raise SystemExit("No evaluable queries. Fill data/eval/queries.csv (and qrels_manual.csv for genre/mood).")
    n_queries = per_query["qid"].nunique()
    if args.split == "test" and n_queries != EXPECTED_TEST_QUERIES:
        print(f"note: {n_queries} test queries evaluated (the report plans {EXPECTED_TEST_QUERIES})")
    summary = summarize(per_query)

    out = config.get_paths().results
    out.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out / "results.csv", index=False, float_format="%.4f")
    per_query.to_csv(out / "results_per_query.csv", index=False, float_format="%.4f")
    (out / "results_table.tex").write_text(latex_body(summary))

    pd.set_option("display.width", 140)
    fmt = {m: "{:.3f}".format for m in METRICS}
    print(f"\n=== Overall ({args.split}, {n_queries} queries) ===")
    print(summary[summary["type"] == "all"][["mode", *METRICS, "n"]].to_string(index=False, formatters=fmt))
    print("\n=== By query type ===")
    print(summary[summary["type"] != "all"][["type", "mode", *METRICS, "n"]].to_string(index=False, formatters=fmt))
    print(f"\nwrote {out / 'results.csv'}, {out / 'results_per_query.csv'}, {out / 'results_table.tex'}")


if __name__ == "__main__":
    main()
