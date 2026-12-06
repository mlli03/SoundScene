from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from soundscene import config  # noqa: E402

REAL_MOVIES = config.REPO_ROOT / "data" / "movies_metadata.csv"


@pytest.fixture(scope="session")
def demo_dir(tmp_path_factory) -> Path:
    """Synthetic demo dataset, fully built (prep + index when available)."""
    if not REAL_MOVIES.exists():
        pytest.skip("data/movies_metadata.csv not found")
    from soundscene import prep_movies, prep_placements, prep_tracks
    from soundscene.demo import make_demo
    from soundscene.lastfm import LastFM

    dest = make_demo(tmp_path_factory.mktemp("demo"))
    old = os.environ.get("SOUNDSCENE_DATA_DIR")
    os.environ["SOUNDSCENE_DATA_DIR"] = str(dest)
    try:
        dest.joinpath("processed").mkdir(exist_ok=True)
        client = LastFM(api_key="")
        prep_movies.run()
        prep_placements.run(client)
        prep_tracks.run(client)
        try:
            from soundscene import index
        except ImportError:
            index = None
        if index is not None:
            index.run()
    finally:
        if old is None:
            os.environ.pop("SOUNDSCENE_DATA_DIR", None)
        else:
            os.environ["SOUNDSCENE_DATA_DIR"] = old
    return dest


@pytest.fixture()
def use_demo(demo_dir, monkeypatch) -> Path:
    monkeypatch.setenv("SOUNDSCENE_DATA_DIR", str(demo_dir))
    return demo_dir
