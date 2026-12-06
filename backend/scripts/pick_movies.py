"""Write data/raw/movie_shortlist.csv: the films the team curates placements for.

The 150 most-voted movies released in or after 1990 with >= 50 votes and a
non-empty overview. Run from backend/:  python scripts/pick_movies.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from soundscene import config  # noqa: E402
from soundscene.prep_movies import clean, load_raw  # noqa: E402


def main() -> None:
    paths = config.get_paths()
    movies = clean(load_raw(paths.movies_csv))
    recent = movies[movies["year"].fillna(0) >= config.SHORTLIST_MIN_YEAR]
    top = recent.sort_values(["vote_count", "tmdb_id"], ascending=[False, True]).head(config.SHORTLIST_SIZE)
    out = top[["tmdb_id", "title", "year", "vote_count"]].copy()
    out["genres"] = top["genres"].map("|".join)
    out["curator"] = ""
    paths.raw.mkdir(parents=True, exist_ok=True)
    out.to_csv(paths.shortlist_csv, index=False)
    print(out.to_string(index=False))
    print(f"\n{len(out)} rows -> {paths.shortlist_csv}")


if __name__ == "__main__":
    main()
