"""Phase 4: session profile p_u built from clicks and likes (in-memory, demo only)."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import config
from .index import Index
from .lastfm import LastFM, parse_user_top_tracks
from .text import track_id as make_track_id

ACTION_WEIGHTS = {"click": config.CLICK_WEIGHT, "like": config.LIKE_WEIGHT}


@dataclass
class SessionProfile:
    interactions: list[tuple[str, float]] = field(default_factory=list)

    def add(self, track_id: str, action: str) -> None:
        """Decay all earlier weights by PROFILE_DECAY, then append this interaction."""
        if action not in ACTION_WEIGHTS:
            raise ValueError(f"unknown action {action!r}; expected one of {sorted(ACTION_WEIGHTS)}")
        self.interactions = [(t, w * config.PROFILE_DECAY) for t, w in self.interactions]
        self.interactions.append((track_id, ACTION_WEIGHTS[action]))

    def seed(self, track_ids: list[str], weight: float = 1.0) -> None:
        """Add tracks without decay (used for Last.fm seeding)."""
        self.interactions.extend((t, weight) for t in track_ids)

    def vector(self, idx: Index) -> np.ndarray:
        """Weighted mean of x_t, L2-normalized; zeros when there is no usable history."""
        dim = idx.X_tracks.shape[1]
        total = np.zeros(dim, dtype=np.float32)
        weight_sum = 0.0
        for tid, w in self.interactions:
            if tid in idx.track_pos:
                total += w * idx.track_vec(tid)
                weight_sum += w
        if weight_sum == 0:
            return total
        mean = total / weight_sum
        norm = np.linalg.norm(mean)
        return mean / norm if norm > 0 else mean


SESSIONS: dict[str, SessionProfile] = {}


def get_profile(session_id: str | None) -> SessionProfile:
    if not session_id:
        return SessionProfile()
    return SESSIONS.setdefault(session_id, SessionProfile())


def from_lastfm_user(username: str, idx: Index, client: LastFM | None = None,
                     profile: SessionProfile | None = None) -> tuple[SessionProfile, list[str]]:
    """Seed a profile from user.getTopTracks (limit 50), keeping only tracks in the catalog."""
    client = client or LastFM()
    profile = profile or SessionProfile()
    found = []
    for title, artist, _ in parse_user_top_tracks(client.user_top_tracks(username)):
        tid = make_track_id(artist, title)
        if tid in idx.track_pos and tid not in found:
            found.append(tid)
    profile.seed(found)
    return profile, found
