export type Intent = "media" | "song" | "genre" | "mood" | "both";
export type Mode = "tfidf" | "bm25" | "norerank" | "full";

export interface Term {
  value: number;
  weight?: number;
  contribution?: number;
}
export type Breakdown = Record<string, Term>;

export interface Appearance {
  tmdb_id: number;
  title: string;
  year: number | null;
  scene_description: string;
  timestamp_sec: number | null;
}

export interface Placement {
  track_id: string;
  title: string;
  artist: string;
  scene_description: string;
  timestamp_sec: number | null;
  order_in_movie: number;
}

export interface Track {
  kind: "track";
  id: string;
  title: string;
  artist: string;
  tags: string[];
  listeners: number;
  movies: Appearance[];
  score?: number;
  breakdown?: Breakdown;
  sources?: string[];
}

export interface Movie {
  kind: "movie";
  id: number;
  title: string;
  year: number | null;
  genres: string[];
  overview: string;
  placements: Placement[];
  score?: number;
  breakdown?: Breakdown;
  sources?: string[];
}

export interface SearchResponse {
  query: string;
  intent: Intent;
  tags: string[];
  mode: Mode;
  tracks: Track[];
  movies: Movie[];
}

export interface Playlist {
  tmdb_id: number;
  title: string;
  placed: Placement[];
  similar: { track_id: string; title: string; artist: string; similarity: number; from_movies: string[] }[];
}
