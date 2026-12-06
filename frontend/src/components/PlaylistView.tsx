import { useState } from "react";
import { formatTime } from "../api";
import type { Playlist } from "../types";

export function playlistText(pl: Playlist): string {
  const lines = [`${pl.title} — scene playlist`, ""];
  pl.placed.forEach((p, i) => {
    const ts = formatTime(p.timestamp_sec);
    lines.push(`${i + 1}. ${p.title} — ${p.artist}${ts ? ` [${ts}]` : ""}${p.scene_description ? ` (${p.scene_description})` : ""}`);
  });
  if (pl.similar.length) {
    lines.push("", "If you like these:");
    pl.similar.forEach((s, i) => {
      lines.push(`${pl.placed.length + i + 1}. ${s.title} — ${s.artist}${s.from_movies.length ? ` (from ${s.from_movies.join(", ")})` : ""}`);
    });
  }
  return lines.join("\n");
}

export function PlaylistView({ playlist, onOpenTrack }: { playlist: Playlist; onOpenTrack: (id: string) => void }) {
  const [copied, setCopied] = useState(false);
  const copy = async () => {
    await navigator.clipboard.writeText(playlistText(playlist));
    setCopied(true);
    setTimeout(() => setCopied(false), 1500);
  };
  return (
    <section className="detail">
      <div className="detail-head">
        <h2>{playlist.title} · playlist</h2>
        <button className="btn" onClick={copy}>
          {copied ? "Copied" : "Copy as text"}
        </button>
      </div>
      <h4>In scene order</h4>
      <ol className="scene-list">
        {playlist.placed.map((p) => (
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
      {playlist.similar.length > 0 && (
        <>
          <h4>Similar songs from other films</h4>
          <ol className="scene-list" start={playlist.placed.length + 1}>
            {playlist.similar.map((s) => (
              <li key={s.track_id}>
                <button className="link" onClick={() => onOpenTrack(s.track_id)}>
                  {s.title}
                </button>
                <span className="sub"> · {s.artist}</span>
                {s.from_movies.length ? <div className="scene">from {s.from_movies.join(", ")}</div> : null}
              </li>
            ))}
          </ol>
        </>
      )}
      <pre className="plain">{playlistText(playlist)}</pre>
    </section>
  );
}
