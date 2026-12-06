# Deviations from the build plan

Changes and interpretations made while implementing the plan. Update the report where these matter.

## Layout
- `pick_movies.py` lives in `backend/scripts/` with the other scripts (the plan mentions both `scripts/` and the
  `backend/scripts/` layout). Run every script from `backend/`.
- `movie_shortlist.csv` gets an extra blank `curator` column so the team can split the films.
- Added `soundscene/demo.py` and `scripts/make_demo.py`: a small, clearly synthetic dataset (5 real films, ~30 well-known
  songs, made-up Last.fm numbers and tags) used by the tests and for trying the UI before curation is done. It never
  touches `data/`; it writes to `data_demo/`.
- All data paths can be redirected with the `SOUNDSCENE_DATA_DIR` environment variable (used by tests and the demo).

## Phase 2 — preprocessing
- `track_id` is computed from the **Last.fm-corrected** artist and title (after `autocorrect=1`), so different raw
  spellings of the same song share one id. When autocorrect folds two rows of one film onto the same track, they are
  merged (this is counted in step 5 of `prep_report.json`).
- A `tmdb_id` typed into `placements.csv` that is not among the 9,106 cleaned movies is treated as unmatched (step 2).
- Merged duplicate rows keep every distinct scene description, joined with ` | `.
- Step 5 needs a helper file, `processed/track_matches.parquet` (the Last.fm `track.getInfo` results), which
  `prep_tracks.py` reads.
- `similar.parquet` (the `track.getSimilar` precompute) is built in `prep_tracks.py`, so `build_all.py --prep-only`
  already makes every Last.fm call; indexing and querying never call the API.

## Phase 3 — indexing
- The movie indexes (BM25, TF-IDF, tag vectors) contain only **films that have placements** after filtering, not all
  9,106 TMDB movies. Otherwise song→movie results would be flooded with films that have no songs.
- The tag TF-IDF vectorizer is fitted on track tag lists **and** movie genre lists, so movie genre vectors share the
  vocabulary with track tag vectors. Track tag TF is binary (each kept tag counts once); IDF does the weighting.
- TMDB genre names are mapped to tags with the same synonym table as Last.fm tags (e.g. Science Fiction → sci-fi).

## Phase 4 — retrieval
- **Router uses title-only BM25 first.** The plan compares the top BM25 score of the full song and movie indexes. But
  every song document contains the titles of its movies, and movie documents are long (overviews), so the full-document
  comparison sent most movie-title queries to `song` or `both` ("Pulp Fiction" → song, "Shrek" → both on the demo
  data). The router now applies the same 1.5× ratio rule to two small title-only BM25 indexes (movie title; song title +
  artist) and falls back to the full-document scores only when no title matches (e.g. scene-description queries).
  `Route.basis` records which was used. Candidate generation and scoring still use the full documents.
- **Tag rule skips exact titles.** A query that exactly equals a catalog song or movie title is not treated as a
  genre/mood query even if it contains a tag word (otherwise "Jailhouse Rock" would route to genre).
- Mood tags from `config.MOOD_TAGS` are added to the router vocabulary even if no track carries them yet.
- `q_tags` is built from every vocabulary tag found in the query, whatever the intent; for most title queries it is
  empty and the tag term is 0.
- `g(q,t)` for Last.fm similarity uses the match score divided by the largest match in the candidate pool.
- `from_lastfm_user` seeds matched tracks with weight 1.0 each, without decay (decaying 50 seed tracks would leave only
  the last few). Clicks and likes after that decay as specified.
- `scene_playlist` orders by `timestamp_sec` only when **every** placement of the film has a timestamp; otherwise it
  uses `order_in_movie`, so partially timed films are not scrambled.
- `search()` always returns both `tracks` and `movies` lists; the one the intent does not use is empty.
- Baseline modes `tfidf`/`bm25` rank the whole index of the intent's result kind (no candidates, no re-ranking).

## Phase 5 — API and UI
- Added `GET /health` (catalog size and active weights).
- The UI sends `click` to `/interact` whenever a **song** is opened (track page). Opening a movie sends nothing,
  because `/interact` and the profile are defined over tracks.
- The search bar has a small ranking-mode selector (full / no rerank / BM25 / TF-IDF) so the baselines can be shown live
  in the demo. Default is `full`.
- `frontend/.env.example` sets `VITE_API_URL` (default `http://localhost:8000`).

## Phase 6 — evaluation
- Metric code lives in `soundscene/metrics.py` (shared by `evaluate.py` and `tune_weights.py`, and unit-tested).
- `evaluate.py` also writes `results/results_per_query.csv`; queries whose relevant set is empty in the catalog
  (e.g. a target film that was filtered out) are skipped with a warning rather than scored 0.
- The profile term is always 0 offline (no session), so w3 never changes a ranking during tuning and many weight
  vectors tie exactly. `tune_weights.py` breaks remaining ties (after MAP, then nDCG@10) by the smallest L1 distance
  to the default weights.
- `results_table.tex` row labels: TF-IDF, BM25, Full (no rerank), Full + MMR; best value per column in bold. Rename
  them to match the report's Table 2 if needed.
- `kappa.py` writes `data/eval/disagreements.csv`; filling its `resolved` column and rerunning with `--resolved`
  applies the resolutions.
- `pool_for_labeling.py` gives both annotators the same shuffled order (seed 42) and refuses to overwrite an existing
  sheet without `--force`.
