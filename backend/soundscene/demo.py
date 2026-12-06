"""A small SYNTHETIC dataset for tests and for trying the UI before curation is done.

Movies are real TMDB rows. Song placements are well-known examples, but the scene
descriptions are brief and the Last.fm numbers, tags and similarity scores are
MADE UP. Never mix this into data/ or report numbers from it.

make_demo(dest) writes a self-contained data folder (movies_metadata.csv subset,
raw/placements.csv, eval/*.csv) and seeds dest/cache/lastfm with fake responses
in the exact format the real API returns, so the real cached client is exercised.
"""
from __future__ import annotations

import csv
import random
from pathlib import Path

import pandas as pd

from . import config
from .lastfm import LastFM
from .text import track_id

NOTE = "DEMO (synthetic) - not curated data"

# movie, year, tmdb_id ('' = fill by title match), song, artist, scene, timestamp
PLACEMENTS: list[tuple[str, str, str, str, str, str, str]] = [
    ("Pulp Fiction", "1994", "680", "Misirlou", "Dick Dale & His Del-Tones", "opening credits after the diner hold-up", "0:04:05"),
    ("Pulp Fiction", "1994", "680", "Jungle Boogie", "Kool & the Gang", "Vincent and Jules drive to the apartment", "0:04:30"),
    ("Pulp Fiction", "1994", "680", "Jungle Boogie", "Kool & the Gang", "Vincent and Jules drive to the apartment", "0:04:30"),
    ("Pulp Fiction", "1994", "680", "Misirlou (Remastered 2011)", "Dick Dale & His Del-Tones", "end of the opening titles", ""),
    ("Pulp Fiction", "1994", "680", "Let's Stay Together", "Al Green", "Marsellus talks to Butch in the bar", "0:20:00"),
    ("Pulp Fiction", "1994", "680", "Son of a Preacher Man", "Dusty Springfield", "Vincent arrives at Mia's house", "0:24:30"),
    ("Pulp Fiction", "1994", "680", "You Never Can Tell", "Chuck Berry", "the twist contest at Jack Rabbit Slim's", "0:38:00"),
    ("Pulp Fiction", "1994", "680", "Girl, You'll Be a Woman Soon", "Urge Overkill", "Mia dances alone in the house", "0:43:00"),
    ("Pulp Fiction", "1994", "680", "Main Title Score", "Studio Orchestra", "background score", ""),
    ("Pulp Fiction", "1994", "680", "Unknown Demo Song", "Nobody In Particular", "radio in the background", ""),
    ("Guardians of the Galaxy", "2014", "", "Come and Get Your Love", "Redbone", "Peter dances through the ruins on Morag", "0:04:00"),
    ("Guardians of the Galaxy", "2014", "", "Hooked on a Feeling", "Blue Swede", "Peter in the Kyln prison", "0:30:00"),
    ("Guardians of the Galaxy", "2014", "", "Escape (The Piña Colada Song)", "Rupert Holmes", "Peter retrieves his Walkman in the prison", "0:44:00"),
    ("Guardians of the Galaxy", "2014", "", "Cherry Bomb", "The Runaways", "the team suits up for the final battle", "1:28:00"),
    ("Guardians of the Galaxy", "2014", "", "Moonage Daydream", "David Bowie", "arrival at Knowhere", "0:55:00"),
    ("Guardians of the Galaxy", "2014", "", "Ain't No Mountain High Enough", "Marvin Gaye & Tammi Terrell", "closing scene with the cassette from his mother", "1:55:00"),
    ("Forrest Gump", "1994", "", "Hound Dog", "Elvis Presley", "young Forrest's leg braces dance", "0:08:00"),
    ("Forrest Gump", "1994", "", "Fortunate Son", "Creedence Clearwater Revival", "arrival in Vietnam", "0:50:00"),
    ("Forrest Gump", "1994", "", "California Dreamin'", "The Mamas & the Papas", "Jenny drifts through the late sixties", "1:10:00"),
    ("Forrest Gump", "1994", "", "Mrs. Robinson", "Simon & Garfunkel", "Forrest meets the president", "1:20:00"),
    ("Forrest Gump", "1994", "", "Sweet Home Alabama", "Lynyrd Skynyrd", "Jenny considers jumping from a balcony", "1:30:00"),
    ("Forrest Gump", "1994", "", "Running on Empty", "Jackson Browne", "Forrest runs across the country", "1:45:00"),
    ("Forrest Gump", "1994", "", "Obscure Tune", "Small Garage Band", "bar scene", ""),
    ("Reservoir Dogs", "1993", "", "Little Green Bag", "George Baker Selection", "opening slow-motion walk", "0:08:00"),
    ("Reservoir Dogs", "1993", "", "Hooked on a Feeling", "Blue Swede", "K-Billy radio in the car", "0:20:00"),
    ("Reservoir Dogs", "1993", "", "I Gotcha", "Joe Tex", "Mr. Pink and Mr. White argue in the warehouse", "0:25:00"),
    ("Reservoir Dogs", "1993", "", "Stuck in the Middle with You", "Stealers Wheel", "Mr. Blonde and the cop in the warehouse", "0:55:00"),
    ("Reservoir Dogs", "1993", "", "Coconut", "Harry Nilsson", "end credits", "1:35:00"),
    ("Reservoir Dogs", "1993", "", "Fool for Love", "Sandy Rogers", "radio while Mr. Orange waits", "0:40:00"),
    ("Shrek", "2001", "808", "All Star", "Smash Mouth", "opening walk through the swamp", "0:02:00"),
    ("Shrek", "2001", "808", "Hallelujah", "Rufus Wainwright", "Shrek and Fiona apart, sad montage", "1:05:00"),
    ("Shrek", "2001", "808", "My Beloved Monster", "Eels", "Shrek and Fiona's date in the forest", "0:50:00"),
    ("Shrek", "2001", "808", "Stay Home", "Self", "Shrek returns to the swamp", "0:15:00"),
    ("Shrek", "2001", "808", "I'm a Believer", "Smash Mouth", "closing party", "1:25:00"),
    ("Shrek", "2001", "808", "Best Years of Our Lives", "Baha Men", "end credits dance", "1:27:00"),
    ("Baby Driver", "2017", "339403", "Bellbottoms", "The Jon Spencer Blues Explosion", "opening getaway", "0:03:00"),
    ("Baby Driver", "2017", "339403", "Harlem Shuffle", "Bob & Earl", "coffee run", "0:08:00"),
    ("Baby Driver", "2017", "339403", "Brighton Rock", "Queen", "final chase", "1:40:00"),
    ("Not A Real Film", "1999", "", "Some Song", "Some Artist", "nothing", ""),
]

# canonical (title, artist) -> (listeners, [(tag, count)])
TRACKS: dict[tuple[str, str], tuple[int, list[tuple[str, int]]]] = {
    ("Misirlou", "Dick Dale & His Del-Tones"): (900_000, [("surf rock", 100), ("instrumental", 80), ("60s", 60), ("energetic", 40), ("seen live", 30)]),
    ("Jungle Boogie", "Kool & the Gang"): (700_000, [("funk", 100), ("70s", 80), ("soul", 60), ("groovy", 40), ("party", 30)]),
    ("Let's Stay Together", "Al Green"): (1_100_000, [("soul", 100), ("70s", 70), ("romantic", 60), ("r&b", 50)]),
    ("Son of a Preacher Man", "Dusty Springfield"): (1_000_000, [("soul", 100), ("60s", 80), ("oldies", 60), ("female vocalists", 40)]),
    ("You Never Can Tell", "Chuck Berry"): (600_000, [("rock and roll", 100), ("60s", 80), ("oldies", 60), ("upbeat", 40)]),
    ("Girl, You'll Be a Woman Soon", "Urge Overkill"): (500_000, [("alternative rock", 100), ("90s", 80), ("rock", 60), ("dark", 40)]),
    ("Come and Get Your Love", "Redbone"): (1_200_000, [("70s", 100), ("funk", 80), ("soul", 60), ("upbeat", 50), ("groovy", 40)]),
    ("Hooked on a Feeling", "Blue Swede"): (1_300_000, [("70s", 100), ("pop", 80), ("upbeat", 60), ("oldies", 50)]),
    ("Escape (The Piña Colada Song)", "Rupert Holmes"): (900_000, [("70s", 100), ("soft rock", 80), ("pop", 60), ("happy", 50)]),
    ("Cherry Bomb", "The Runaways"): (800_000, [("punk", 100), ("rock", 80), ("70s", 60), ("energetic", 50), ("female vocalists", 40)]),
    ("Moonage Daydream", "David Bowie"): (1_000_000, [("glam rock", 100), ("70s", 80), ("rock", 60), ("dreamy", 40), ("david bowie", 30)]),
    ("Ain't No Mountain High Enough", "Marvin Gaye & Tammi Terrell"): (1_500_000, [("soul", 100), ("motown", 90), ("60s", 70), ("romantic", 60), ("happy", 50)]),
    ("Hound Dog", "Elvis Presley"): (1_400_000, [("rock and roll", 100), ("50s", 90), ("oldies", 70), ("energetic", 40)]),
    ("Fortunate Son", "Creedence Clearwater Revival"): (2_000_000, [("classic rock", 100), ("60s", 80), ("rock", 70), ("protest", 40)]),
    ("California Dreamin'", "The Mamas & the Papas"): (1_800_000, [("60s", 100), ("folk rock", 80), ("oldies", 70), ("melancholy", 40)]),
    ("Mrs. Robinson", "Simon & Garfunkel"): (1_600_000, [("folk", 100), ("60s", 80), ("folk rock", 70), ("chill", 40)]),
    ("Sweet Home Alabama", "Lynyrd Skynyrd"): (2_200_000, [("classic rock", 100), ("southern rock", 90), ("70s", 70), ("upbeat", 40)]),
    ("Running on Empty", "Jackson Browne"): (400_000, [("singer-songwriter", 100), ("70s", 80), ("rock", 60), ("chill", 30)]),
    ("Obscure Tune", "Small Garage Band"): (300, [("rock", 20)]),
    ("Little Green Bag", "George Baker Selection"): (450_000, [("70s", 100), ("rock", 70), ("groovy", 50)]),
    ("I Gotcha", "Joe Tex"): (200_000, [("soul", 100), ("funk", 80), ("70s", 70), ("groovy", 40)]),
    ("Stuck in the Middle with You", "Stealers Wheel"): (1_500_000, [("70s", 100), ("classic rock", 80), ("folk rock", 60), ("upbeat", 40)]),
    ("Coconut", "Harry Nilsson"): (500_000, [("70s", 100), ("pop", 70), ("fun", 50), ("singer-songwriter", 40)]),
    ("Fool for Love", "Sandy Rogers"): (20_000, [("country", 100), ("80s", 60), ("sad", 50)]),
    ("All Star", "Smash Mouth"): (1_900_000, [("pop rock", 100), ("90s", 90), ("upbeat", 60), ("fun", 50)]),
    ("Hallelujah", "Rufus Wainwright"): (1_000_000, [("singer-songwriter", 100), ("sad", 80), ("melancholy", 70), ("chill", 40)]),
    ("My Beloved Monster", "Eels"): (350_000, [("indie", 100), ("alternative rock", 80), ("90s", 60), ("romantic", 40)]),
    ("Stay Home", "Self"): (60_000, [("alternative rock", 100), ("indie", 70), ("90s", 60)]),
    ("I'm a Believer", "Smash Mouth"): (800_000, [("pop rock", 100), ("90s", 80), ("happy", 60), ("cover", 30)]),
    ("Best Years of Our Lives", "Baha Men"): (150_000, [("pop", 100), ("00s", 80), ("happy", 60), ("upbeat", 50)]),
    ("Bellbottoms", "The Jon Spencer Blues Explosion"): (300_000, [("blues rock", 100), ("garage rock", 80), ("energetic", 50)]),
    ("Harlem Shuffle", "Bob & Earl"): (250_000, [("soul", 100), ("60s", 80), ("groovy", 50)]),
    ("Brighton Rock", "Queen"): (700_000, [("classic rock", 100), ("70s", 80), ("rock", 70)]),
}

# Raw spellings that Last.fm autocorrect maps onto a canonical track.
ALIASES = {("Misirlou (Remastered 2011)", "Dick Dale & His Del-Tones"): ("Misirlou", "Dick Dale & His Del-Tones")}

DEMO_USER = "demo_user"
DEMO_USER_TRACKS = [("Hallelujah", "Rufus Wainwright"), ("California Dreamin'", "The Mamas & the Papas"),
                    ("Mrs. Robinson", "Simon & Garfunkel"), ("Not In Catalog", "Unknown Artist")]


def _info_response(title: str, artist: str, listeners: int) -> dict:
    return {"track": {"name": title, "artist": {"name": artist}, "mbid": "",
                      "listeners": str(listeners), "playcount": str(listeners * 9)}}


def _jaccard(a: set[str], b: set[str]) -> float:
    return len(a & b) / len(a | b) if a | b else 0.0


def seed_lastfm_cache(client: LastFM) -> None:
    """Write fake responses for every call the pipeline will make on the demo data."""
    for _, _, _, song, artist, _, _ in PLACEMENTS:
        canon = ALIASES.get((song, artist), (song, artist))
        if canon in TRACKS:
            data = _info_response(*canon, TRACKS[canon][0])
        else:
            data = {"error": 6, "message": "Track not found", "links": []}
        client.write_cache("track.getInfo", {"artist": artist, "track": song, "autocorrect": 1}, data)

    tag_sets = {k: {t for t, _ in tags} for k, (_, tags) in TRACKS.items()}
    for (title, artist), (_, tags) in TRACKS.items():
        params = {"artist": artist, "track": title, "autocorrect": 1}
        client.write_cache("track.getTopTags", params, {"toptags": {"tag": [
            {"name": t, "count": c} for t, c in tags]}})
        sims = sorted(
            ((_jaccard(tag_sets[(title, artist)], s), k) for k, s in tag_sets.items() if k != (title, artist)),
            reverse=True,
        )[:10]
        tracks = [{"name": k[0], "artist": {"name": k[1]}, "match": round(m, 4)} for m, k in sims if m > 0]
        tracks.append({"name": "Some Song Not In The Catalog", "artist": {"name": "Elsewhere"}, "match": 0.9})
        client.write_cache("track.getSimilar", {**params, "limit": config.SIMILAR_LIMIT},
                           {"similartracks": {"track": tracks}})

    client.write_cache("user.getTopTracks", {"user": DEMO_USER, "limit": config.USER_TOP_TRACKS_LIMIT},
                       {"toptracks": {"track": [{"name": t, "artist": {"name": a}, "playcount": "50"}
                                                for t, a in DEMO_USER_TRACKS]}})


def write_movies_subset(src: Path, dest: Path, extra_rows: int = 400) -> None:
    """Copy the demo films plus a slice of other films from the real TMDB file."""
    df = pd.read_csv(src, low_memory=False)
    ids = {"680", "118340", "13", "500", "808", "339403"}
    picked = pd.concat([df[df["id"].astype(str).isin(ids)], df.head(extra_rows)]).drop_duplicates("id")
    dest.parent.mkdir(parents=True, exist_ok=True)
    picked.to_csv(dest, index=False)


def write_eval(dest: Path) -> None:
    tid = lambda t, a: track_id(a, t)  # noqa: E731
    queries = [
        # qid, split, type, query, target
        ("d1", "dev", "media2song", "Pulp Fiction", "680"),
        ("d2", "dev", "media2song", "Shrek", "808"),
        ("d3", "dev", "song2media", "Hooked on a Feeling", tid("Hooked on a Feeling", "Blue Swede")),
        ("d4", "dev", "song2media", "All Star Smash Mouth", tid("All Star", "Smash Mouth")),
        ("d5", "dev", "genre", "soul", ""),
        ("d6", "dev", "mood", "upbeat", ""),
        ("t1", "test", "media2song", "Guardians of the Galaxy", "118340"),
        ("t2", "test", "media2song", "Forrest Gump", "13"),
        ("t3", "test", "media2song", "Reservoir Dogs", "500"),
        ("t4", "test", "song2media", "Son of a Preacher Man", tid("Son of a Preacher Man", "Dusty Springfield")),
        ("t5", "test", "song2media", "Stuck in the Middle with You", tid("Stuck in the Middle with You", "Stealers Wheel")),
        ("t6", "test", "genre", "classic rock", ""),
        ("t7", "test", "mood", "sad", ""),
        ("t8", "test", "mood", "romantic", ""),
    ]
    dest.mkdir(parents=True, exist_ok=True)
    with open(dest / "queries.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["qid", "split", "type", "query", "target_id"])
        w.writerows(queries)
    # Synthetic qrels: a track is relevant to a genre/mood query if it carries that tag.
    tag_of = {"d5": "soul", "d6": "upbeat", "t6": "classic rock", "t7": "sad", "t8": "romantic"}
    with open(dest / "qrels_manual.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["qid", "doc_id", "relevant"])
        for qid, tag in tag_of.items():
            for (title, artist), (_, tags) in TRACKS.items():
                if any(t == tag for t, _ in tags):
                    w.writerow([qid, tid(title, artist), 1])


def make_demo(dest: Path, movies_src: Path | None = None) -> Path:
    random.seed(config.SEED)
    dest = Path(dest)
    write_movies_subset(movies_src or (config.REPO_ROOT / "data" / "movies_metadata.csv"), dest / "movies_metadata.csv")
    (dest / "raw").mkdir(parents=True, exist_ok=True)
    with open(dest / "raw" / "placements.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["movie_title", "release_year", "tmdb_id", "song_title", "artist",
                    "scene_description", "timestamp", "source_note"])
        for row in PLACEMENTS:
            w.writerow([*row, NOTE])
    write_eval(dest / "eval")
    seed_lastfm_cache(LastFM(api_key="", cache_dir=dest / "cache" / "lastfm"))
    return dest
