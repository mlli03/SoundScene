"""Cached, throttled Last.fm client.

Every response is cached on disk under data/cache/lastfm/<method>/<sha1>.json,
keyed by method + params (never the API key), so re-runs make no new calls.
Calls are throttled to config.LASTFM_MAX_RPS and retried with exponential
backoff on HTTP 429/5xx and Last.fm's transient error codes.
"""
from __future__ import annotations

import hashlib
import json
import threading
import time
from pathlib import Path
from typing import Any, Callable

import requests

from . import config

# Last.fm error codes that are worth retrying: 8 operation failed, 11 service offline,
# 16 temporarily unavailable, 29 rate limit exceeded.
_RETRY_CODES = {8, 11, 16, 29}


class LastFMError(RuntimeError):
    pass


class LastFMUnavailable(LastFMError):
    """Raised when a response is not cached and no API key is configured."""


def cache_key(method: str, params: dict[str, Any]) -> str:
    clean = {k: str(v) for k, v in sorted(params.items()) if k not in ("api_key", "format")}
    blob = json.dumps({"method": method, "params": clean}, sort_keys=True)
    return hashlib.sha1(blob.encode("utf-8")).hexdigest()


class LastFM:
    def __init__(
        self,
        api_key: str | None = None,
        cache_dir: Path | None = None,
        max_rps: float = config.LASTFM_MAX_RPS,
        max_retries: int = config.LASTFM_MAX_RETRIES,
        session: requests.Session | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.api_key = api_key if api_key is not None else config.lastfm_api_key()
        self.cache_dir = cache_dir or config.get_paths().cache
        self.min_interval = 1.0 / max_rps
        self.max_retries = max_retries
        self.session = session or requests.Session()
        self._sleep = sleep
        self._last_call = 0.0
        self._lock = threading.Lock()
        self.network_calls = 0

    # ------------------------------------------------------------ cache
    def cache_path(self, method: str, params: dict[str, Any]) -> Path:
        return self.cache_dir / method / f"{cache_key(method, params)}.json"

    def write_cache(self, method: str, params: dict[str, Any], data: dict[str, Any]) -> None:
        path = self.cache_path(method, params)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data))

    # ------------------------------------------------------------ core call
    def call(self, method: str, **params: Any) -> dict[str, Any]:
        path = self.cache_path(method, params)
        if path.exists():
            return json.loads(path.read_text())
        if not self.api_key:
            raise LastFMUnavailable(
                f"No cached response for {method} {params} and LASTFM_API_KEY is not set (see .env.example)."
            )
        data = self._fetch(method, params)
        self.write_cache(method, params, data)
        return data

    def _throttle(self) -> None:
        with self._lock:
            wait = self._last_call + self.min_interval - time.monotonic()
            if wait > 0:
                self._sleep(wait)
            self._last_call = time.monotonic()

    def _fetch(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        query = {**params, "method": method, "api_key": self.api_key, "format": "json"}
        for attempt in range(self.max_retries + 1):
            self._throttle()
            self.network_calls += 1
            try:
                resp = self.session.get(config.LASTFM_URL, params=query, timeout=20)
            except requests.RequestException as exc:
                if attempt == self.max_retries:
                    raise LastFMError(f"{method} failed: {exc}") from exc
                self._sleep(2 ** attempt)
                continue
            if resp.status_code == 429 or resp.status_code >= 500:
                if attempt == self.max_retries:
                    raise LastFMError(f"{method} failed with HTTP {resp.status_code}")
                self._sleep(2 ** attempt)
                continue
            data = resp.json()
            if isinstance(data, dict) and data.get("error") in _RETRY_CODES and attempt < self.max_retries:
                self._sleep(2 ** attempt)
                continue
            # Non-retryable Last.fm errors (e.g. 6 "Track not found") are valid answers: cache them.
            return data
        raise LastFMError(f"{method} failed after {self.max_retries} retries")

    # ------------------------------------------------------------ helpers
    def track_info(self, artist: str, title: str) -> dict[str, Any]:
        return self.call("track.getInfo", artist=artist, track=title, autocorrect=1)

    def top_tags(self, artist: str, title: str) -> dict[str, Any]:
        return self.call("track.getTopTags", artist=artist, track=title, autocorrect=1)

    def similar(self, artist: str, title: str, limit: int = config.SIMILAR_LIMIT) -> dict[str, Any]:
        return self.call("track.getSimilar", artist=artist, track=title, autocorrect=1, limit=limit)

    def user_top_tracks(self, user: str, limit: int = config.USER_TOP_TRACKS_LIMIT) -> dict[str, Any]:
        return self.call("user.getTopTracks", user=user, limit=limit)


# ---------------------------------------------------------------- response parsers
def parse_track_info(data: dict[str, Any]) -> dict[str, Any] | None:
    """Corrected title/artist, mbid, listeners and playcount; None if Last.fm has no match."""
    track = data.get("track") if isinstance(data, dict) else None
    if not track:
        return None
    artist = track.get("artist")
    artist_name = artist.get("name") if isinstance(artist, dict) else artist
    return {
        "lfm_title": track.get("name", ""),
        "lfm_artist": artist_name or "",
        "mbid": track.get("mbid", "") or "",
        "listeners": int(track.get("listeners", 0) or 0),
        "playcount": int(track.get("playcount", 0) or 0),
    }


def parse_top_tags(data: dict[str, Any]) -> list[tuple[str, int]]:
    tags = (data.get("toptags") or {}).get("tag", []) if isinstance(data, dict) else []
    if isinstance(tags, dict):
        tags = [tags]
    return [(t.get("name", ""), int(t.get("count", 0) or 0)) for t in tags]


def parse_similar(data: dict[str, Any]) -> list[tuple[str, str, float]]:
    tracks = (data.get("similartracks") or {}).get("track", []) if isinstance(data, dict) else []
    if isinstance(tracks, dict):
        tracks = [tracks]
    out = []
    for t in tracks:
        artist = t.get("artist")
        artist_name = artist.get("name") if isinstance(artist, dict) else artist
        out.append((t.get("name", ""), artist_name or "", float(t.get("match", 0) or 0)))
    return out


def parse_user_top_tracks(data: dict[str, Any]) -> list[tuple[str, str, int]]:
    tracks = (data.get("toptracks") or {}).get("track", []) if isinstance(data, dict) else []
    if isinstance(tracks, dict):
        tracks = [tracks]
    out = []
    for t in tracks:
        artist = t.get("artist")
        artist_name = artist.get("name") if isinstance(artist, dict) else artist
        out.append((t.get("name", ""), artist_name or "", int(t.get("playcount", 0) or 0)))
    return out
