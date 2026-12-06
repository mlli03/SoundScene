"""Phase 5: FastAPI app.  Run from backend/:  uvicorn soundscene.api:app --reload"""
from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from . import config
from . import index as index_mod
from .index import Index
from .lastfm import LastFMError
from .profile import from_lastfm_user, get_profile
from .rerank import scene_playlist
from .search import movie_payload, search, track_payload

STATE: dict[str, Index] = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    path = config.get_paths().index_pkl
    if path.exists():
        STATE["index"] = index_mod.load(path)
    yield
    STATE.clear()


app = FastAPI(title="SoundScene", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def idx() -> Index:
    if "index" not in STATE:
        path = config.get_paths().index_pkl
        if not path.exists():
            raise HTTPException(503, f"No index at {path}. Run: python scripts/build_all.py")
        STATE["index"] = index_mod.load(path)
    return STATE["index"]


class Interaction(BaseModel):
    session_id: str
    track_id: str
    action: Literal["click", "like"]


class LastfmProfile(BaseModel):
    session_id: str
    username: str


@app.get("/health")
def health() -> dict:
    i = idx()
    return {"ok": True, "tracks": len(i.tracks), "movies": len(i.movies), "weights": config.load_weights()}


@app.get("/search")
def search_endpoint(q: str = Query(..., min_length=1), session_id: str | None = None,
                    k: int = Query(config.TOP_K, ge=1, le=50),
                    mode: Literal["tfidf", "bm25", "norerank", "full"] = "full") -> dict:
    return search(q, session_id=session_id, k=k, mode=mode, idx=idx())


@app.get("/movie/{tmdb_id}")
def movie(tmdb_id: int) -> dict:
    i = idx()
    if tmdb_id not in i.movie_pos:
        raise HTTPException(404, "movie not in catalog")
    return movie_payload(tmdb_id, i)


@app.get("/track/{track_id}")
def track(track_id: str) -> dict:
    i = idx()
    if track_id not in i.track_pos:
        raise HTTPException(404, "track not in catalog")
    return track_payload(track_id, i)


@app.get("/playlist/{tmdb_id}")
def playlist(tmdb_id: int) -> dict:
    i = idx()
    if tmdb_id not in i.movie_pos:
        raise HTTPException(404, "movie not in catalog")
    return scene_playlist(tmdb_id, i)


@app.post("/interact")
def interact(body: Interaction) -> dict:
    if body.track_id not in idx().track_pos:
        raise HTTPException(404, "track not in catalog")
    profile = get_profile(body.session_id)
    profile.add(body.track_id, body.action)
    return {"ok": True, "interactions": len(profile.interactions)}


@app.post("/profile/lastfm")
def profile_lastfm(body: LastfmProfile) -> dict:
    try:
        profile, found = from_lastfm_user(body.username, idx(), profile=get_profile(body.session_id))
    except LastFMError as exc:
        raise HTTPException(502, f"Last.fm lookup failed: {exc}") from exc
    i = idx()
    return {"ok": True, "matched": len(found),
            "tracks": [{"id": t, "title": i.track(t)["title"], "artist": i.track(t)["artist"]} for t in found],
            "interactions": len(profile.interactions)}
