import React from "react";
import type { SeriesQueryResponse } from "../types";

interface Props {
  results: SeriesQueryResponse[];
}

export const MissingnessHeatmap: React.FC<Props> = ({ results }) => {
  if (results.length === 0) return null;

  const decades: number[] = [];
  for (let d = 1800; d <= 2010; d += 10) decades.push(d);

  const cellState = (r: SeriesQueryResponse, decStart: number) => {
    const slice = r.series.filter((o) => o.year >= decStart && o.year < decStart + 10);
    if (slice.length === 0) return "unavail";
    const obs = slice.filter((o) => o.status.status === "observed").length;
    const cens = slice.filter((o) => o.status.status === "censored_below_threshold").length;
    const mzero = slice.filter((o) => o.status.status === "measurable_zero").length;
    if (obs > 0) return obs === slice.length ? "obs-full" : "obs-part";
    if (mzero > 0) return "mzero";
    if (cens > 0) return "censored";
    return "unavail";
  };

  return (
    <div className="panel-card">
      <h3>Decadal Missingness &amp; Censoring Heatmap</h3>
      <div className="heatmap-scroll">
        <table className="heatmap-table">
          <thead>
            <tr>
              <th>Corpus</th>
              {decades.map((d) => (
                <th key={d}>{d}s</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {results.map((r) => (
              <tr key={r.corpus}>
                <td><strong>{r.corpus}</strong></td>
                {decades.map((d) => {
                  const st = cellState(r, d);
                  return (
                    <td key={d} className={`hm-cell hm-${st}`} title={`${r.corpus} ${d}s: ${st}`} />
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
};
