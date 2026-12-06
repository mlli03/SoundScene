"""Run Phase 2 (preprocessing) and Phase 3 (indexing) end to end.

    python scripts/build_all.py               # prep + index
    python scripts/build_all.py --prep-only   # Phase 2 only
    python scripts/build_all.py --index-only  # Phase 3 only (reuses processed/*.parquet)

Last.fm responses are cached under data/cache/lastfm, so re-runs make no new calls.
"""
from __future__ import annotations

import argparse
import random

import _bootstrap  # noqa: F401
import numpy as np

from soundscene import config, prep_movies, prep_placements, prep_tracks
import sys

from soundscene.lastfm import LastFM, LastFMUnavailable


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--prep-only", action="store_true")
    group.add_argument("--index-only", action="store_true")
    parser.add_argument("--min-placements", type=int, default=config.MIN_PLACEMENTS_PER_MOVIE,
                        help="keep movies with at least this many placements (default %(default)s)")
    args = parser.parse_args()

    random.seed(config.SEED)
    np.random.seed(config.SEED)
    paths = config.get_paths()
    paths.processed.mkdir(parents=True, exist_ok=True)
    print(f"data dir: {paths.data}")

    if not args.index_only:
        client = LastFM()
        prep_movies.run()
        try:
            prep_placements.run(client, min_placements=args.min_placements)
            prep_tracks.run(client)
        except LastFMUnavailable as exc:
            sys.exit(f"\nERROR: {exc}\nCopy .env.example to .env at the repo root and add your Last.fm API key.")
        print(f"Last.fm network calls this run: {client.network_calls}")
    if not args.prep_only:
        from soundscene import index
        index.run()


if __name__ == "__main__":
    main()
