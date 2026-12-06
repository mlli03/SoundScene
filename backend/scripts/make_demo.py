"""Build the SYNTHETIC demo dataset in <repo>/data_demo and run the full build on it.

    python scripts/make_demo.py
    SOUNDSCENE_DATA_DIR=../data_demo uvicorn soundscene.api:app --reload

The Last.fm numbers, tags and similarity in the demo are made up; use it only to try
the pipeline and UI before curation is done.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import _bootstrap  # noqa: F401

from soundscene import config
from soundscene.demo import make_demo


def main() -> None:
    dest = config.REPO_ROOT / "data_demo"
    make_demo(dest)
    print(f"demo data written to {dest}")
    env = {**os.environ, "SOUNDSCENE_DATA_DIR": str(dest)}
    subprocess.run([sys.executable, str(Path(__file__).with_name("build_all.py"))], check=True, env=env)


if __name__ == "__main__":
    main()
