# SoundScene

A search system that links songs to the movies they appear in (UW INFO 376, information retrieval).
Search both ways — **movie → the songs placed in it** and **song → the movies it appears in** — or by
**genre** or **mood**, and turn a movie's songs into a scene-ordered playlist.

```
placements.csv ─┐                         ┌─ BM25 / TF-IDF (songs, movies)
movies_metadata ├─ prep (Phase 2) ─ index ┤                              ┌─ scoring ─ MMR ─ API ─ React UI
Last.fm (cached)┘                         └─ tag vectors ─ router ─ candidates (BM25, placement graph,
                                                                    Last.fm similar, tag match)
```

Deviations from the build plan (things the report may need to mention) are listed in
[`docs/DEVIATIONS.md`](docs/DEVIATIONS.md).

## 1. Setup

Python 3.11+ and Node 18+.

```bash
cd backend
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

cd ../frontend
npm install
```

### The `.env` step

Get a free API key at <https://www.last.fm/api/account/create>, then at the **repo root**:

```bash
cp .env.example .env
# edit .env:  LASTFM_API_KEY=your_key
```

`.env` is git-ignored; never commit a key. Every Last.fm response is cached in `data/cache/lastfm/`
(throttled to 4 requests/s, retried with backoff on 429/5xx), so a re-run makes no new calls. Each teammate's
cache is local; deleting it only means the calls are made again.

## 2. Curating placements

1. `python scripts/pick_movies.py` (from `backend/`) writes `data/raw/movie_shortlist.csv`: the 150 most-voted
   movies from 1990 on with ≥ 50 votes and an overview. Put your name in the `curator` column for the films you take
   (~38 each; ~10 songs per film; if time is short, 50 films total is fine).
2. Add rows to `data/raw/placements.csv`. **Delete the 3 example rows first.**

| column | notes |
|---|---|
| `movie_title`, `release_year` | as on TMDB; used to fill `tmdb_id` when it is blank |
| `tmdb_id` | optional (copy it from the shortlist to be safe) |
| `song_title`, `artist` | as credited; suffixes like `(Remastered 2011)` or `feat. X` are fine |
| `scene_description` | one short sentence: what happens on screen |
| `timestamp` | optional, `H:MM:SS` or `MM:SS` |
| `source_note` | free text, e.g. `Tunefind listing, entered by hand` |

Rules:
- **Hand-entered only.** Do not scrape Tunefind, WhatSong or any other site.
- **One row per song per scene.** If a song plays in two scenes, add two rows; the pipeline merges them and keeps both
  scene descriptions.
- Skip score cues (`score`, `cue`, `untitled`, `instrumental theme` are filtered automatically; the pattern is
  `SCORE_CUE_PATTERN` in `backend/soundscene/config.py`).
- Films with fewer than 5 surviving placements are dropped.

After a build, check `data/processed/unmatched_movies.csv` for titles that did not match TMDB (fix the year or add the
`tmdb_id`), and `data/processed/prep_report.json` for the per-step counts that go in **Table 1**.

## 3. Build

All commands from `backend/`:

```bash
python scripts/build_all.py --prep-only   # Phase 2: movies, placements, tracks, Last.fm similar
python scripts/build_all.py --index-only  # Phase 3: BM25 / TF-IDF / tag vectors -> data/processed/index.pkl
python scripts/build_all.py               # both
pytest                                    # all tests (they use the synthetic demo data, no API key needed)
```

### Try it before curation is done (synthetic demo)

```bash
python scripts/make_demo.py     # writes ../data_demo/ (5 films, ~30 songs) and builds it
SOUNDSCENE_DATA_DIR=../data_demo uvicorn soundscene.api:app --reload
```

The demo's Last.fm numbers, tags and similarity scores are **made up**: never report results from it.

## 4. Run the API and UI

```bash
# terminal 1 (backend/)
uvicorn soundscene.api:app --reload             # http://localhost:8000/docs

# terminal 2 (frontend/)
npm run dev                                     # http://localhost:5173
```

| endpoint | |
|---|---|
| `GET /search?q=&session_id=&k=10&mode=full` | `mode` ∈ `tfidf`, `bm25`, `norerank`, `full` |
| `GET /movie/{tmdb_id}` | movie + placements in scene order |
| `GET /track/{track_id}` | track + the movies it appears in |
| `GET /playlist/{tmdb_id}` | scene playlist + up to 5 similar songs from other films |
| `POST /interact` | `{session_id, track_id, action: "click" \| "like"}` |
| `POST /profile/lastfm` | `{session_id, username}` seeds the session from the user's top tracks |

Scoring: `s = 0.35·bm25 + 0.15·tag + 0.10·profile + 0.30·graph + 0.10·pop` (defaults in `config.py`; replaced by
`data/processed/weights.json` once `tune_weights.py` has run). Hover "Why this result?" in the UI to see each term.

## 5. Evaluation

1. Fill `data/eval/queries.csv` (`qid,split,type,query,target_id`): `type` ∈ `media2song`, `song2media`, `genre`,
   `mood`; `split` ∈ `dev`, `test` (the report uses 40 test queries). `target_id` is the TMDB id for `media2song`
   and the `track_id` for `song2media` (look it up in `data/processed/tracks.parquet` or via `/search`); blank for
   genre/mood.
2. Label the genre/mood queries (next section).
3. Tune on dev, then evaluate on test:

```bash
python scripts/tune_weights.py    # grid search on dev, writes data/processed/weights.json, prints top 5
python scripts/evaluate.py        # all 4 modes on test -> results/results.csv, results/results_table.tex
```

`results_table.tex` is the tabular body for **Table 2** (`P@5 & P@10 & MAP & MRR & nDCG@10 & Diversity`, best
values in bold); `results_per_query.csv` has every query × mode. Note that offline queries carry no session, so the
profile term is always 0 in the evaluation.

## 6. Labeling the qrels (genre/mood)

```bash
python scripts/pool_for_labeling.py --annotators monica varsha
#   -> data/eval/to_label_monica.csv, data/eval/to_label_varsha.csv
#      top 20 from all 4 modes per query, shuffled, no mode info
```

Each labeler fills `relevant` with `1` or `0` **independently**. Then:

```bash
python scripts/kappa.py data/eval/to_label_monica.csv data/eval/to_label_varsha.csv
#   prints Cohen's kappa, writes data/eval/qrels_manual.csv and data/eval/disagreements.csv
```

Disagreements count as **not relevant** unless resolved: fill `resolved` (1/0) in `disagreements.csv` together and
rerun with `--resolved data/eval/disagreements.csv`.

## Layout

```
data/                 movies_metadata.csv, raw/placements.csv, eval/*.csv, cache/ + processed/ (git-ignored)
backend/soundscene/   config, text, lastfm, prep_*, index, router, candidates, scoring, rerank, profile,
                      search, metrics, api, demo
backend/scripts/      pick_movies, build_all, evaluate, tune_weights, pool_for_labeling, kappa, make_demo
backend/tests/        pytest, one file per module
frontend/             React + Vite + TypeScript
docs/DEVIATIONS.md    changes from the build plan
```
