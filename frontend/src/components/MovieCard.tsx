import { formatTime } from "../api";
import type { Movie } from "../types";
import { WhyHover } from "./WhyHover";

interface Props {
  movie: Movie;
  onOpen: (id: number) => void;
  onOpenTrack: (id: string) => void;
  onPlaylist: (id: number) => void;
}

export function MovieCard({ movie, onOpen, onOpenTrack, onPlaylist }: Props) {
  return (
    <article className="card movie">
      <header>
        <div>
          <h3>
            <button className="link title" onClick={() => onOpen(movie.id)}>
              {movie.title}
            </button>
            {movie.year ? <span className="year"> {movie.year}</span> : null}
          </h3>
          <p className="sub">{movie.genres.join(" · ")}</p>
        </div>
        <WhyHover breakdown={movie.breakdown} score={movie.score} sources={movie.sources} />
      </header>
      <ol className="scene-list">
        {movie.placements.map((p) => (
          <li key={p.track_id}>
            <span className="ts">{formatTime(p.timestamp_sec) || `#${p.order_in_movie}`}</span>
            <button className="link" onClick={() => onOpenTrack(p.track_id)}>
              {p.title}
            </button>
            <span className="sub"> · {p.artist}</span>
            {p.scene_description ? <div className="scene">{p.scene_description}</div> : null}
          </li>
        ))}
      </ol>
      <footer>
        <button className="btn" onClick={() => onPlaylist(movie.id)}>
          Make playlist
        </button>
      </footer>
    </article>
  );
}
