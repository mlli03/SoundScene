import type { Breakdown } from "../types";

const LABELS: Record<string, string> = {
  bm25: "Text match (BM25)",
  tag: "Genre/mood tags",
  profile: "Your session",
  graph: "Movie link / similar",
  pop: "Popularity",
  tfidf: "TF-IDF cosine",
};

export function WhyHover({ breakdown, score, sources }: { breakdown?: Breakdown; score?: number; sources?: string[] }) {
  if (!breakdown) return null;
  const rows = Object.entries(breakdown);
  return (
    <span className="why" tabIndex={0}>
      Why this result?
      <span className="why-pop" role="tooltip">
        <table>
          <thead>
            <tr>
              <th>Term</th>
              <th>Value</th>
              <th>Weight</th>
              <th>Adds</th>
            </tr>
          </thead>
          <tbody>
            {rows.map(([name, t]) => (
              <tr key={name}>
                <td>{LABELS[name] ?? name}</td>
                <td>{t.value.toFixed(2)}</td>
                <td>{t.weight != null ? t.weight.toFixed(2) : "–"}</td>
                <td>{t.contribution != null ? t.contribution.toFixed(3) : "–"}</td>
              </tr>
            ))}
          </tbody>
        </table>
        <div className="why-foot">
          Score <strong>{score?.toFixed(3)}</strong>
          {sources?.length ? <> · from {sources.join(", ")}</> : null}
        </div>
      </span>
    </span>
  );
}
