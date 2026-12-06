import type { Track } from "../types";
import { WhyHover } from "./WhyHover";

interface Props {
  track: Track;
  liked: boolean;
  onLike: (id: string) => void;
  onOpen: (id: string) => void;
  onOpenMovie: (id: number) => void;
}

export function SongCard({ track, liked, onLike, onOpen, onOpenMovie }: Props) {
  return (
    <article className="card song">
      <header>
        <div>
          <h3>{track.title}</h3>
          <p className="sub">{track.artist}</p>
        </div>
        <WhyHover breakdown={track.breakdown} score={track.score} sources={track.sources} />
      </header>
      <ul className="tags">
        {track.tags.slice(0, 3).map((t) => (
          <li key={t}>{t}</li>
        ))}
      </ul>
      <ul className="appearances">
        {track.movies.map((m) => (
          <li key={m.tmdb_id}>
            <button className="link" onClick={() => onOpenMovie(m.tmdb_id)}>
              {m.title}
              {m.year ? ` (${m.year})` : ""}
            </button>
            {m.scene_description ? <span className="scene"> — {m.scene_description}</span> : null}
          </li>
        ))}
      </ul>
      <footer>
        <button className={liked ? "btn liked" : "btn"} onClick={() => onLike(track.id)} aria-pressed={liked}>
          {liked ? "♥ Liked" : "♡ Like"}
        </button>
        <button className="btn ghost" onClick={() => onOpen(track.id)}>
          Open track
        </button>
      </footer>
    </article>
  );
}
