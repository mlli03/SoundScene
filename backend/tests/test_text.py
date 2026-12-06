from soundscene.text import normalize, normalize_tag, parse_timestamp, tokenize, track_id


def test_normalize_strips_versions_accents_and_punctuation():
    assert normalize("Misirlou (Remastered 2011)") == "misirlou"
    assert normalize("Misirlou - Remastered 2011") == "misirlou"
    assert normalize("Lose Yourself (feat. Someone)") == "lose yourself"
    assert normalize("Lose Yourself feat. Someone") == "lose yourself"
    assert normalize('Hallelujah (From "Shrek")') == "hallelujah"
    assert normalize("Beyoncé") == "beyonce"
    assert normalize("Girl, You'll Be a Woman Soon!") == "girl you ll be a woman soon"
    assert normalize(None) == ""


def test_track_id_is_stable_across_spellings():
    assert track_id("Dick Dale", "Misirlou (Remastered)") == track_id("dick dale", "Misirlou")
    assert len(track_id("a", "b")) == 12


def test_tokenize_drops_stopwords_and_keeps_alnum():
    assert tokenize("The Return of the King 2003") == ["return", "king", "2003"]


def test_tag_synonyms():
    assert normalize_tag("Hip Hop") == "hip-hop"
    assert normalize_tag("rap") == "hip-hop"
    assert normalize_tag("R&B") == "rnb"
    assert normalize_tag("Synth-Pop") == "synthpop"


def test_parse_timestamp():
    assert parse_timestamp("1:02:03") == 3723
    assert parse_timestamp("02:03") == 123
    assert parse_timestamp("") is None
    assert parse_timestamp("abc") is None
