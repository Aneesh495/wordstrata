import React, { useMemo, useState } from "react";
import { computeTwoCorpusEventStudy } from "../did_client";
import type { MultiCorpusSeriesResult } from "../types";

interface Props {
  queryData: MultiCorpusSeriesResult | null;
}

export const EventStudyPanel: React.FC<Props> = ({ queryData }) => {
  const [shockYear, setShockYear] = useState(1990);

  const did = useMemo(() => {
    if (!queryData || queryData.results.length < 2) return null;
    return computeTwoCorpusEventStudy(queryData.results[0], queryData.results[1], shockYear, 8);
  }, [queryData, shockYear]);

  const width = 460;
  const height = 165;
  const pad = 28;
  const maxAbs = Math.max(0.25, ...(did?.points.map((p) => Math.max(Math.abs(p.ciLow), Math.abs(p.ciHigh))) ?? [0.25]));

  const toX = (rel: number) => pad + ((rel + 8) / 16) * (width - 2 * pad);
  const toY = (val: number) => height / 2 - (val / maxAbs) * (height / 2 - pad);

  return (
    <section className="panel-card">
      <div className="card-header">
        <div>
          <h3>Regional Difference-in-Differences Event Study</h3>
          <span className="meta-line">
            Treated minus Control log1p(PPM) centered on t = -1 before historical shock
          </span>
        </div>
        <label className="chip-input">
          Shock Year:
          <input
            type="number"
            min={1820}
            max={2010}
            value={shockYear}
            onChange={(e) => setShockYear(Math.max(1820, Math.min(2010, Number(e.target.value) || 1990)))}
          />
        </label>
      </div>

      {!did ? (
        <p className="muted-note">
          Requires at least two selected corpora with Observed values around {shockYear}.
        </p>
      ) : (
        <>
          <svg viewBox={`0 0 ${width} ${height}`} className="chart-svg" role="img" aria-label="Event study plot">
            <line x1={pad} y1={toY(0)} x2={width - pad} y2={toY(0)} stroke="var(--border)" strokeDasharray="3 3" />
            <line x1={toX(-0.5)} y1={pad} x2={toX(-0.5)} y2={height - pad} stroke="#dc2626" strokeDasharray="4 2" />
            {did.points.map((pt) => {
              const x = toX(pt.relYear);
              return (
                <g key={pt.relYear}>
                  <line x1={x} y1={toY(pt.ciLow)} x2={x} y2={toY(pt.ciHigh)} stroke="var(--accent)" strokeWidth="1.4" />
                  <circle
                    cx={x}
                    cy={toY(pt.diffMean)}
                    r="3.2"
                    fill={pt.prePeriod ? "#64748b" : "#2563eb"}
                  >
                    <title>{`k=${pt.relYear}: diff=${pt.diffMean}`}</title>
                  </circle>
                </g>
              );
            })}
          </svg>
          <div className="summary-strip" style={{ marginTop: "0.5rem" }}>
            <span className="status-chip">ATT: {did.didAtt >= 0 ? "+" : ""}{did.didAtt.toFixed(3)} log-pts</span>
            <span className="status-chip">Pre-trend slope: {did.preTrendSlope.toFixed(4)}</span>
            <span className="status-chip">
              Pre-trend check: <strong>{did.parallelPreCheck ? "Parallel plausible" : "Pre-trend drift"}</strong>
            </span>
          </div>
        </>
      )}
    </section>
  );
};
