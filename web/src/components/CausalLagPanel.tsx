import React from "react";
import { computeStationaryLeadLagCcf } from "../analytics";
import type { MultiCorpusSeriesResult } from "../types";

interface Props {
  queryData: MultiCorpusSeriesResult | null;
}

export const CausalLagPanel: React.FC<Props> = ({ queryData }) => {
  if (!queryData || queryData.results.length < 2) return null;

  const sA = queryData.results[0];
  const sB = queryData.results[1];
  const lags = computeStationaryLeadLagCcf(sA.series, sB.series, 8);
  const peak = lags.reduce((a, b) => (Math.abs(b.corrR) > Math.abs(a.corrR) ? b : a));

  const w = 520;
  const h = 170;
  const padL = 36;
  const padR = 14;
  const padT = 18;
  const padB = 24;
  const plotW = w - padL - padR;
  const plotH = h - padT - padB;
  const midY = padT + plotH * 0.5;
  const slotW = plotW / lags.length;

  return (
    <section className="panel-card" aria-label="Cross-corpus stationary lead-lag correlogram">
      <div className="card-header">
        <div>
          <h3>
            Stationary Lead-Lag Correlogram (<code>{sA.corpus}</code> vs <code>{sB.corpus}</code>)
          </h3>
          <p className="meta-line">
            Diff-log correlations across [-8, +8] yrs | Peak lag: <strong>{peak.lagYears} yr</strong> (r={peak.corrR}, pairs={peak.nPairs})
          </p>
        </div>
      </div>

      <svg viewBox={`0 0 ${w} ${h}`} className="sub-svg" role="img" aria-label="Lead-lag cross-correlation bars">
        <line x1={padL} y1={midY} x2={padL + plotW} y2={midY} stroke="#64748b" />
        {lags.map((pt, idx) => {
          const bx = padL + idx * slotW + 2;
          const bw = Math.max(slotW - 4, 4);
          const barH = Math.abs(pt.corrR) * (plotH * 0.48);
          const by = pt.corrR >= 0 ? midY - barH : midY;
          const isPeak = pt.lagYears === peak.lagYears && Math.abs(pt.corrR) > 0;
          const fill = isPeak ? "#dc2626" : pt.corrR >= 0 ? "#2563eb" : "#7c3aed";
          return (
            <g key={pt.lagYears}>
              <rect x={bx} y={by} width={bw} height={Math.max(barH, 1.5)} fill={fill} opacity="0.85">
                <title>Lag {pt.lagYears} yr: r={pt.corrR} ({pt.nPairs} pairs)</title>
              </rect>
              {pt.lagYears % 2 === 0 && (
                <text x={bx + bw / 2} y={h - 6} className="axis-label" textAnchor="middle">
                  {pt.lagYears}
                </text>
              )}
            </g>
          );
        })}
        <text x={4} y={padT + 10} className="axis-label">+1</text>
        <text x={4} y={midY + 4} className="axis-label">0</text>
        <text x={4} y={padT + plotH} className="axis-label">-1</text>
      </svg>
    </section>
  );
};
