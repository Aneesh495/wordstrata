import React from "react";
import { fitZipfPowerLaw } from "../analytics";
import type { CorpusId, ZipfRankEntry } from "../types";

interface Props {
  corpus: CorpusId;
  zipf: ZipfRankEntry[];
  onSelectTerm: (term: string) => void;
}

export const ZipfMandelbrotPanel: React.FC<Props> = ({ corpus, zipf, onSelectTerm }) => {
  const fit = fitZipfPowerLaw(zipf);
  if (!fit) return null;

  const w = 520;
  const h = 185;
  const padL = 44;
  const padR = 16;
  const padT = 18;
  const padB = 26;
  const plotW = w - padL - padR;
  const plotH = h - padT - padB;

  const maxX = Math.max(...fit.points.map((p) => p.logRank), 0.1);
  const minY = Math.min(...fit.points.map((p) => Math.min(p.logCount, p.fittedLogCount)));
  const maxY = Math.max(...fit.points.map((p) => Math.max(p.logCount, p.fittedLogCount)));
  const ySpan = Math.max(maxY - minY, 0.1);

  const sx = (lx: number) => padL + (lx / maxX) * plotW;
  const sy = (ly: number) => padT + plotH - ((ly - minY) / ySpan) * plotH;

  const first = fit.points[0];
  const last = fit.points[fit.points.length - 1];

  return (
    <section className="panel-card" aria-label="Zipf log-log rank scaling plot">
      <div className="card-header">
        <div>
          <h3>Zipf Log-Log Power-Law Diagnostic (<code>{corpus}</code>)</h3>
          <p className="meta-line">
            Exponent alpha = <strong>{fit.exponentAlpha}</strong> | R^2 = {fit.rSquared} over top {fit.points.length} lexicon entries
          </p>
        </div>
      </div>

      <svg viewBox={`0 0 ${w} ${h}`} className="sub-svg" role="img" aria-label="Zipf log10 rank vs log10 count">
        <line x1={padL} y1={padT + plotH} x2={padL + plotW} y2={padT + plotH} stroke="#94a3b8" />
        <line x1={padL} y1={padT} x2={padL} y2={padT + plotH} stroke="#94a3b8" />
        {first && last && (
          <line
            x1={sx(first.logRank)}
            y1={sy(first.fittedLogCount)}
            x2={sx(last.logRank)}
            y2={sy(last.fittedLogCount)}
            stroke="#dc2626"
            strokeWidth={1.6}
            strokeDasharray="4 3"
          />
        )}
        {fit.points.map((pt) => (
          <circle
            key={pt.rank}
            cx={sx(pt.logRank)}
            cy={sy(pt.logCount)}
            r={3}
            fill="#2563eb"
            opacity="0.75"
            style={{ cursor: "pointer" }}
            onClick={() => onSelectTerm(pt.term)}
          >
            <title>#{pt.rank} {pt.term}: log10(count)={pt.logCount}</title>
          </circle>
        ))}
        <text x={padL} y={h - 6} className="axis-label">log10(rank) 0</text>
        <text x={padL + plotW - 40} y={h - 6} className="axis-label">{maxX.toFixed(2)}</text>
        <text x={4} y={padT + 10} className="axis-label">{maxY.toFixed(1)}</text>
      </svg>
    </section>
  );
};
