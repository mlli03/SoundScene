import pandas as pd

from soundscene.prep_movies import clean, load_raw, parse_genres

HEADER = "id,title,release_date,overview,genres,vote_count,popularity\n"


def test_parse_genres_handles_bad_input():
    assert parse_genres("[{'id': 1, 'name': 'Drama'}, {'id': 2, 'name': 'Comedy'}]") == ["Drama", "Comedy"]
    assert parse_genres("not a list") == []
    assert parse_genres(float("nan")) == []


def test_clean_filters_votes_overview_duplicates_and_bad_ids(tmp_path):
    csv = tmp_path / "m.csv"
    csv.write_text(HEADER + "\n".join([
        "1,Good,2000-01-01,An overview,\"[{'id': 1, 'name': 'Drama'}]\",100,5.0",
        "1,Good dup,2000-01-01,An overview,[],100,5.0",
        "2,Few votes,2000-01-01,An overview,[],10,1.0",
        "3,No overview,2000-01-01,,[],100,1.0",
        "1997-08-20,Malformed,,x,[],100,1.0",
    ]) + "\n")
    out = clean(load_raw(csv))
    assert list(out["tmdb_id"]) == [1]
    assert out.loc[0, "genres"] == ["Drama"]
    assert out.loc[0, "year"] == 2000
    assert set(out.columns) == {"tmdb_id", "title", "year", "overview", "genres", "popularity", "vote_count"}


def test_demo_movies_parquet(use_demo):
    movies = pd.read_parquet(use_demo / "processed" / "movies.parquet")
    assert 680 in set(movies["tmdb_id"])
