import React from "react";
import { decimateGapAware } from "../decimate";
import type { MetricMode, SeriesQueryResponse } from "../types";

interface Props {
  results: SeriesQueryResponse[];
  mode: MetricMode;
}

export const SmallMultiplesPanel: React.FC<Props> = ({ results, mode }) => {
  return (
    <div className="multiples-grid">
      {results.map((r) => {
        const dec = decimateGapAware(r.series, mode, 1, 90);
        const pts = dec.segments.flat();
        const maxVal = Math.max(1e-9, ...pts.map((p) => p.value));
        const minY = r.summary.start_year;
        const maxY = Math.max(minY + 1, r.summary.end_year);

        const w = 240;
        const h = 72;
        const sx = (yr: number) => 8 + ((yr - minY) / (maxY - minY)) * (w - 16);
        const sy = (v: number) => h - 8 - (v / maxVal) * (h - 16);

        return (
          <div key={r.corpus} className="multiple-card">
            <div className="multiple-head">
              <strong>{r.corpus}</strong>
              <span className="badge">{r.partition_complete ? "complete" : "partial-slice"}</span>
            </div>
            <svg viewBox={`0 0 ${w} ${h}`} className="sparkline-svg" aria-label={`${r.corpus} sparkline`}>
              {dec.segments.map((seg, i) => {
                if (seg.length < 2) return null;
                const d = seg
                  .map((p, idx) => `${idx === 0 ? "M" : "L"}${sx(p.year).toFixed(1)},${sy(p.value).toFixed(1)}`)
                  .join(" ");
                return <path key={i} d={d} fill="none" stroke="#1b4d7e" strokeWidth={1.8} />;
              })}
            </svg>
            <div className="multiple-meta">
              <span>Peak: {r.summary.peak_year ?? "n/a"}</span>
              <span>Matches: {r.summary.total_match_count.toLocaleString()}</span>
            </div>
          </div>
        );
      })}
    </div>
  );
};
