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
