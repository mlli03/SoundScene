import pytest
from fastapi.testclient import TestClient


@pytest.fixture()
def client(use_demo, monkeypatch):
    from soundscene import api, config
    from soundscene import lastfm as lastfm_mod

    # the Last.fm endpoint reads the demo cache with no key
    monkeypatch.setattr(config, "lastfm_api_key", lambda: "")
    monkeypatch.setattr(lastfm_mod.config, "lastfm_api_key", lambda: "")
    api.STATE.clear()
    with TestClient(api.app) as c:
        yield c
    api.STATE.clear()


def test_search_movie_then_song_then_playlist(client):
    res = client.get("/search", params={"q": "Pulp Fiction", "session_id": "s1"}).json()
    assert res["intent"] == "media"
    song = next(t for t in res["tracks"] if t["title"] == "Son of a Preacher Man")

    track = client.get(f"/track/{song['id']}").json()
    assert {m["title"] for m in track["movies"]} == {"Pulp Fiction"}

    movie = client.get("/movie/680").json()
    assert movie["placements"][0]["title"] == "Misirlou"

    pl = client.get("/playlist/680").json()
    assert len(pl["placed"]) == 6 and pl["similar"]


def test_interact_and_lastfm_profile(client):
    tid = client.get("/search", params={"q": "All Star"}).json()["movies"][0]["placements"][0]["track_id"]
    r = client.post("/interact", json={"session_id": "s2", "track_id": tid, "action": "like"})
    assert r.json()["interactions"] == 1
    assert client.post("/interact", json={"session_id": "s2", "track_id": tid, "action": "nope"}).status_code == 422
    r = client.post("/profile/lastfm", json={"session_id": "s2", "username": "demo_user"}).json()
    assert r["matched"] == 3


def test_404s_and_modes(client):
    assert client.get("/movie/1").status_code == 404
    assert client.get("/track/doesnotexist").status_code == 404
    assert client.get("/search", params={"q": "soul", "mode": "bad"}).status_code == 422
    for mode in ("tfidf", "bm25", "norerank", "full"):
        assert client.get("/search", params={"q": "soul", "mode": mode}).status_code == 200


def test_cors_header(client):
    r = client.get("/search", params={"q": "soul"}, headers={"Origin": "http://localhost:5173"})
    assert r.headers.get("access-control-allow-origin") == "http://localhost:5173"
