import pytest

from soundscene.lastfm import (
    LastFM, LastFMUnavailable, cache_key, parse_similar, parse_top_tags, parse_track_info,
)


class FakeResponse:
    def __init__(self, status, data):
        self.status_code = status
        self._data = data

    def json(self):
        return self._data


class FakeSession:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def get(self, url, params, timeout):
        self.calls.append(params)
        return self.responses.pop(0)


def make_client(tmp_path, responses):
    sleeps = []
    session = FakeSession(responses)
    client = LastFM(api_key="KEY", cache_dir=tmp_path, session=session, sleep=sleeps.append)
    return client, session, sleeps


def test_cache_key_ignores_api_key_and_order():
    assert cache_key("m", {"a": 1, "b": 2, "api_key": "x"}) == cache_key("m", {"b": 2, "a": 1})


def test_retries_on_429_and_5xx_then_caches(tmp_path):
    ok = {"track": {"name": "Song", "artist": {"name": "Artist"}, "listeners": "5000", "playcount": "9"}}
    client, session, sleeps = make_client(tmp_path, [FakeResponse(429, {}), FakeResponse(503, {}), FakeResponse(200, ok)])
    assert client.track_info("Artist", "Song") == ok
    assert len(session.calls) == 3
    assert any(s >= 1 for s in sleeps)  # backoff happened
    # second call comes from disk
    assert client.track_info("Artist", "Song") == ok
    assert len(session.calls) == 3
    cached = client.cache_path("track.getInfo", {"artist": "Artist", "track": "Song", "autocorrect": 1})
    assert cached.exists() and "KEY" not in cached.read_text()


def test_not_found_is_cached_not_retried(tmp_path):
    client, session, _ = make_client(tmp_path, [FakeResponse(200, {"error": 6, "message": "Track not found"})])
    data = client.track_info("x", "y")
    assert parse_track_info(data) is None
    client.track_info("x", "y")
    assert len(session.calls) == 1


def test_throttle_spaces_calls(tmp_path):
    responses = [FakeResponse(200, {"toptags": {"tag": []}}) for _ in range(3)]
    client, _, sleeps = make_client(tmp_path, responses)
    for i in range(3):
        client.top_tags("a", f"t{i}")
    assert sleeps and all(0 < s <= 0.25 for s in sleeps)


def test_missing_key_and_cache_raises(tmp_path):
    with pytest.raises(LastFMUnavailable):
        LastFM(api_key="", cache_dir=tmp_path).track_info("a", "b")


def test_parsers():
    assert parse_top_tags({"toptags": {"tag": {"name": "rock", "count": 100}}}) == [("rock", 100)]
    sims = parse_similar({"similartracks": {"track": [{"name": "S", "artist": {"name": "A"}, "match": "0.5"}]}})
    assert sims == [("S", "A", 0.5)]
