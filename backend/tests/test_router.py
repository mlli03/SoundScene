import pytest

from soundscene import index as index_mod
from soundscene.router import classify, match_tags


@pytest.fixture()
def idx(use_demo):
    return index_mod.load()


@pytest.mark.parametrize("query, intent", [
    ("Pulp Fiction", "media"),
    ("guardians of the galaxy", "media"),
    ("Hooked on a Feeling", "song"),
    ("smash mouth", "song"),
    ("soul", "genre"),
    ("classic rock", "genre"),
    ("sad songs", "mood"),
    ("something upbeat", "mood"),
])
def test_router_eight_queries(idx, query, intent):
    assert classify(query, idx).intent == intent


def test_exact_title_beats_tag_rule(idx):
    # "Coconut" is a song title; it should not be treated as a tag query even if a tag matched
    assert classify("Coconut", idx).intent == "song"


def test_match_tags_whole_words(idx):
    assert "soul" in match_tags("old soul music", idx)
    assert "soul" not in match_tags("soulful", idx)


def test_unknown_query_is_both(idx):
    assert classify("zzzz qqqq", idx).intent == "both"
