import React from "react";
import type { CategoryYearMass, ZipfRankEntry } from "../types";

interface Props {
  zipf: ZipfRankEntry[];
  categories: Record<string, Record<string, CategoryYearMass>>;
  onSelectTerm: (term: string) => void;
}

export const ZipfAndCategoryPanel: React.FC<Props> = ({
  zipf,
  categories,
  onSelectTerm,
}) => {
  const width = 440;
  const height = 240;
  const pad = 40;

  const validZipf = zipf.filter((z) => z.total_match_count > 0 && z.rank > 0);
  const maxLogRank = Math.log10(Math.max(10, ...validZipf.map((z) => z.rank)));
  const maxLogFreq = Math.log10(Math.max(10, ...validZipf.map((z) => z.total_match_count)));

  const sx = (rank: number) =>
    pad + (Math.log10(rank) / Math.max(1, maxLogRank)) * (width - pad * 2);
  const sy = (freq: number) =>
    height - pad - (Math.log10(freq) / Math.max(1, maxLogFreq)) * (height - pad * 2);

  const catTotals = Object.entries(categories)
    .map(([name, years]) => {
      const total = Object.values(years).reduce((acc, y) => acc + y.match_count, 0);
      return { name, total };
    })
    .sort((a, b) => b.total - a.total);
  const grandTotal = Math.max(1, catTotals.reduce((acc, c) => acc + c.total, 0));

  return (
    <div className="split-panels">
      <div className="panel-card">
        <h3>Zipf Rank-Frequency Distribution (Log-Log)</h3>
        <svg viewBox={`0 0 ${width} ${height}`} className="sub-svg">
          <line x1={pad} y1={height - pad} x2={width - pad} y2={height - pad} stroke="#64748b" />
          <line x1={pad} y1={pad} x2={pad} y2={height - pad} stroke="#64748b" />
          {validZipf.slice(0, 150).map((z) => (
            <circle
              key={z.lexeme_id}
              cx={sx(z.rank)}
              cy={sy(z.total_match_count)}
              r={2.8}
              fill="#1b4d7e"
              opacity={0.75}
              style={{ cursor: "pointer" }}
              onClick={() => onSelectTerm(z.canonical)}
            >
              <title>{`#${z.rank} ${z.canonical}: ${z.total_match_count.toLocaleString()}`}</title>
            </circle>
          ))}
          <text x={width / 2} y={height - 10} textAnchor="middle" className="axis-label">
            log10(Rank)
          </text>
          <text x={12} y={height / 2} transform={`rotate(-90 12 ${height / 2})`} textAnchor="middle" className="axis-label">
            log10(Matches)
          </text>
        </svg>
        <div className="top-terms-chips">
          {validZipf.slice(0, 12).map((z) => (
            <button key={z.lexeme_id} className="chip-btn" onClick={() => onSelectTerm(z.canonical)}>
              #{z.rank} {z.canonical}
            </button>
          ))}
        </div>
      </div>

      <div className="panel-card">
        <h3>Lexical Category Token Share</h3>
        <div className="cat-bars">
          {catTotals.map((c) => {
            const pct = (c.total / grandTotal) * 100;
            return (
              <div key={c.name} className="cat-row">
                <span className="cat-name">{c.name}</span>
                <div className="cat-track">
                  <div className="cat-fill" style={{ width: `${Math.max(1, pct)}%` }} />
                </div>
                <span className="cat-val">{pct.toFixed(1)}%</span>
              </div>
            );
          })}
        </div>
      </div>
    </div>
  );
};
