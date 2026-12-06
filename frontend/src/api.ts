import type { Mode, Movie, Playlist, SearchResponse, Track } from "./types";

const BASE = (import.meta.env.VITE_API_URL as string | undefined) ?? "http://localhost:8000";

// One id per page load, kept in memory only (not localStorage).
export const SESSION_ID: string = crypto.randomUUID();

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${BASE}${path}`, {
    ...init,
    headers: { "Content-Type": "application/json", ...(init?.headers ?? {}) },
  });
  if (!res.ok) {
    let detail = res.statusText;
    try {
      detail = (await res.json()).detail ?? detail;
    } catch {
      /* not JSON */
    }
    throw new Error(`${res.status}: ${detail}`);
  }
  return res.json() as Promise<T>;
}

export const api = {
  search: (q: string, mode: Mode = "full", k = 10) =>
    request<SearchResponse>(
      `/search?${new URLSearchParams({ q, mode, k: String(k), session_id: SESSION_ID })}`,
    ),
  movie: (id: number) => request<Movie>(`/movie/${id}`),
  track: (id: string) => request<Track>(`/track/${encodeURIComponent(id)}`),
  playlist: (id: number) => request<Playlist>(`/playlist/${id}`),
  interact: (track_id: string, action: "click" | "like") =>
    request<{ ok: boolean }>("/interact", {
      method: "POST",
      body: JSON.stringify({ session_id: SESSION_ID, track_id, action }),
    }),
  lastfm: (username: string) =>
    request<{ matched: number; tracks: { id: string; title: string; artist: string }[] }>("/profile/lastfm", {
      method: "POST",
      body: JSON.stringify({ session_id: SESSION_ID, username }),
    }),
};

export function formatTime(sec: number | null | undefined): string {
  if (sec == null) return "";
  const h = Math.floor(sec / 3600);
  const m = Math.floor((sec % 3600) / 60);
  const s = Math.floor(sec % 60);
  const mm = h ? String(m).padStart(2, "0") : String(m);
  return `${h ? `${h}:` : ""}${mm}:${String(s).padStart(2, "0")}`;
}
