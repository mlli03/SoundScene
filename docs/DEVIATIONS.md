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
