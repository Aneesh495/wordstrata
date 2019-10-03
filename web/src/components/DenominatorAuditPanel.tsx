import React from "react";
import type { CorpusId, DenominatorRow } from "../types";

interface Props {
  corpus: CorpusId;
  rows: DenominatorRow[];
}

export const DenominatorAuditPanel: React.FC<Props> = ({ corpus, rows }) => {
  const filtered = rows.filter((r) => r.year >= 1800 && r.year <= 2019);
  const maxTokens = Math.max(1, ...filtered.map((r) => r.match_count));
  const maxVols = Math.max(1, ...filtered.map((r) => r.volume_count));

  const w = 440;
  const h = 180;
  const pad = 36;
  const sx = (yr: number) => pad + ((yr - 1800) / 219) * (w - pad * 2);
  const syT = (v: number) => h - pad - (v / maxTokens) * (h - pad * 2);
  const syV = (v: number) => h - pad - (v / maxVols) * (h - pad * 2);

  const tokPath = filtered
    .map((r, i) => `${i === 0 ? "M" : "L"}${sx(r.year).toFixed(1)},${syT(r.match_count).toFixed(1)}`)
    .join(" ");
  const volPath = filtered
    .map((r, i) => `${i === 0 ? "M" : "L"}${sx(r.year).toFixed(1)},${syV(r.volume_count).toFixed(1)}`)
    .join(" ");

  const peakRow = filtered.reduce<DenominatorRow | null>(
    (best, r) => (!best || r.match_count > best.match_count ? r : best),
    null,
  );

  return (
    <div className="panel-card">
      <h3>Denominator &amp; Exposure Mass ({corpus})</h3>
      <svg viewBox={`0 0 ${w} ${h}`} className="sub-svg">
        <line x1={pad} y1={h - pad} x2={w - pad} y2={h - pad} stroke="#64748b" />
        <line x1={pad} y1={pad} x2={pad} y2={h - pad} stroke="#64748b" />
        {filtered.length > 1 && <path d={tokPath} fill="none" stroke="#1b4d7e" strokeWidth={2} />}
        {filtered.length > 1 && (
          <path d={volPath} fill="none" stroke="#c2410c" strokeWidth={1.6} strokeDasharray="4 3" />
        )}
        <text x={pad} y={h - 10} className="axis-label">1800</text>
        <text x={w - pad} y={h - 10} textAnchor="end" className="axis-label">2019</text>
      </svg>
      <div className="multiple-meta">
        <span>Blue: total tokens (peak {peakRow ? `${peakRow.year}: ${(peakRow.match_count / 1e9).toFixed(2)}B` : "n/a"})</span>
        <span>Orange: volumes</span>
      </div>
    </div>
  );
};
