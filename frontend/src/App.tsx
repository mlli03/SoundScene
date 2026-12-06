import { useState } from "react";
import { api } from "./api";
import { MovieCard } from "./components/MovieCard";
import { PlaylistView } from "./components/PlaylistView";
import { SongCard } from "./components/SongCard";
import type { Intent, Mode, Movie, Playlist, SearchResponse, Track } from "./types";

type View =
  | { kind: "results" }
  | { kind: "track"; data: Track }
  | { kind: "movie"; data: Movie }
  | { kind: "playlist"; data: Playlist };

const INTENT_LABEL: Record<Intent, string> = {
  media: "Movie",
  song: "Song",
  genre: "Genre",
  mood: "Mood",
  both: "Movie + Song",
};

export default function App() {
  const [query, setQuery] = useState("");
  const [mode, setMode] = useState<Mode>("full");
  const [results, setResults] = useState<SearchResponse | null>(null);
  const [stack, setStack] = useState<View[]>([{ kind: "results" }]);
  const [liked, setLiked] = useState<Set<string>>(new Set());
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [lfmUser, setLfmUser] = useState("");
  const [lfmStatus, setLfmStatus] = useState<string | null>(null);

  const view = stack[stack.length - 1];
  const push = (v: View) => setStack((s) => [...s, v]);
  const back = () => setStack((s) => (s.length > 1 ? s.slice(0, -1) : s));

  const run = async <T,>(fn: () => Promise<T>): Promise<T | undefined> => {
    setBusy(true);
    setError(null);
    try {
      return await fn();
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
      return undefined;
    } finally {
      setBusy(false);
    }
  };

  const doSearch = async (e?: React.FormEvent) => {
    e?.preventDefault();
    if (!query.trim()) return;
    const res = await run(() => api.search(query.trim(), mode));
    if (res) {
      setResults(res);
      setStack([{ kind: "results" }]);
    }
  };

  const openTrack = async (id: string) => {
    api.interact(id, "click").catch(() => undefined); // every opened song counts as a click
    const data = await run(() => api.track(id));
    if (data) push({ kind: "track", data });
  };
  const openMovie = async (id: number) => {
    const data = await run(() => api.movie(id));
    if (data) push({ kind: "movie", data });
  };
  const openPlaylist = async (id: number) => {
    const data = await run(() => api.playlist(id));
    if (data) push({ kind: "playlist", data });
  };
  const like = async (id: string) => {
    if (liked.has(id)) return;
    await run(() => api.interact(id, "like"));
    setLiked((s) => new Set(s).add(id));
  };
  const personalize = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!lfmUser.trim()) return;
    const res = await run(() => api.lastfm(lfmUser.trim()));
    if (res) setLfmStatus(`Matched ${res.matched} of your top tracks to the catalog.`);
  };

  const songCard = (t: Track) => (
    <SongCard key={t.id} track={t} liked={liked.has(t.id)} onLike={like} onOpen={openTrack} onOpenMovie={openMovie} />
  );
  const movieCard = (m: Movie) => (
    <MovieCard key={m.id} movie={m} onOpen={openMovie} onOpenTrack={openTrack} onPlaylist={openPlaylist} />
  );

  return (
    <div className="app">
      <header className="top">
        <h1 onClick={() => setStack([{ kind: "results" }])}>
          Sound<span>Scene</span>
        </h1>
        <p className="tagline">Songs in movies, both ways.</p>
        <form className="search" onSubmit={doSearch}>
          <input
            autoFocus
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="A movie, a song, a genre or a mood…"
            aria-label="Search"
          />
          <select value={mode} onChange={(e) => setMode(e.target.value as Mode)} aria-label="Ranking mode">
            <option value="full">full</option>
            <option value="norerank">no rerank</option>
            <option value="bm25">BM25 only</option>
            <option value="tfidf">TF-IDF only</option>
          </select>
          <button className="btn primary" disabled={busy}>
            Search
          </button>
        </form>
        <form className="lastfm" onSubmit={personalize}>
          <input
            value={lfmUser}
            onChange={(e) => setLfmUser(e.target.value)}
            placeholder="Personalize with Last.fm username (optional)"
            aria-label="Last.fm username"
          />
          <button className="btn ghost" disabled={busy}>
            Personalize
          </button>
          {lfmStatus && <span className="sub">{lfmStatus}</span>}
        </form>
      </header>

      {error && <div className="error">{error}</div>}

      <main>
        {stack.length > 1 && (
          <button className="link back" onClick={back}>
            ← Back
          </button>
        )}

        {view.kind === "results" && results && (
          <>
            <div className="intent">
              <span className={`chip ${results.intent}`}>{INTENT_LABEL[results.intent]}</span>
              <span className="sub">
                {results.tracks.length + results.movies.length} results for “{results.query}”
                {results.tags.length ? ` · tags: ${results.tags.join(", ")}` : ""}
              </span>
            </div>
            {results.tracks.length + results.movies.length === 0 && <p className="sub">No matches in the catalog.</p>}
            {results.movies.length > 0 && (
              <section>
                {results.intent === "both" && <h2>Movies</h2>}
                <div className="grid">{results.movies.map(movieCard)}</div>
              </section>
            )}
            {results.tracks.length > 0 && (
              <section>
                {results.intent === "both" && <h2>Songs</h2>}
                <div className="grid">{results.tracks.map(songCard)}</div>
              </section>
            )}
          </>
        )}

        {view.kind === "results" && !results && (
          <p className="hint">
            Try a movie title to see its songs in scene order, a song to see the films it appears in, or a genre or mood
            like “soul” or “upbeat”.
          </p>
        )}

        {view.kind === "track" && (
          <section className="detail">
            {songCard(view.data)}
            <p className="sub">{view.data.listeners.toLocaleString()} Last.fm listeners · tags: {view.data.tags.join(", ")}</p>
          </section>
        )}

        {view.kind === "movie" && (
          <section className="detail">
            <p className="overview">{view.data.overview}</p>
            {movieCard(view.data)}
          </section>
        )}

        {view.kind === "playlist" && <PlaylistView playlist={view.data} onOpenTrack={openTrack} />}
      </main>
    </div>
  );
}
