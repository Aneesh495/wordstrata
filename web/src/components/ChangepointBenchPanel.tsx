import React from "react";
import { detectClientChangepoints } from "../analytics";
import type { SeriesQueryResponse } from "../types";

interface Props {
  seriesResult: SeriesQueryResponse | undefined;
}

export const ChangepointBenchPanel: React.FC<Props> = ({ seriesResult }) => {
  if (!seriesResult) return null;

  const cp = detectClientChangepoints(seriesResult.series);
  const w = 520;
  const h = 175;
  const padL = 42;
  const padR = 14;
  const padT = 18;
  const padB = 24;
  const plotW = w - padL - padR;
  const plotH = h - padT - padB;

  const pts = cp.cusumPath;
  const minY = pts.length > 0 ? pts[0].year : seriesResult.summary.start_year;
  const maxY = pts.length > 0 ? pts[pts.length - 1].year : seriesResult.summary.end_year;
  const ySpan = Math.max(maxY - minY, 1);
  const bound = Math.max(cp.maxAbsCusum, 1.15);

  const xOf = (yr: number) => padL + ((yr - minY) / ySpan) * plotW;
  const yOf = (val: number) => padT + plotH * 0.5 - (val / (2 * bound)) * plotH;
  const pathStr = pts.map((p) => `${xOf(p.year).toFixed(1)},${yOf(p.value).toFixed(1)}`).join(" ");

  return (
    <section className="panel-card" aria-label="Piecewise BIC changepoint and CUSUM stability">
      <div className="card-header">
        <div>
          <h3>Piecewise BIC Structural Break &amp; CUSUM (<code>{seriesResult.corpus}</code>)</h3>
          <p className="meta-line">
            {cp.breakYear !== null ? (
              <>
                Best split: <strong>{cp.breakYear}</strong> | delta-BIC: {cp.deltaBic} (
                {cp.isSignificant ? "significant >= 6.0" : "below threshold"}) | Pre:{" "}
                {cp.slopeBeforePerDecade}/dec vs Post: {cp.slopeAfterPerDecade}/dec
              </>
            ) : (
              "Insufficient observed points for segmented break search."
            )}
          </p>
        </div>
      </div>

      {pts.length >= 2 && (
        <svg viewBox={`0 0 ${w} ${h}`} className="sub-svg" role="img" aria-label="Recursive OLS CUSUM stability trace">
          <line x1={padL} y1={yOf(0)} x2={padL + plotW} y2={yOf(0)} stroke="#cbd5e1" />
          <line x1={padL} y1={yOf(0.95)} x2={padL + plotW} y2={yOf(0.95)} stroke="#f59e0b" strokeDasharray="4 3" />
          <line x1={padL} y1={yOf(-0.95)} x2={padL + plotW} y2={yOf(-0.95)} stroke="#f59e0b" strokeDasharray="4 3" />
          {cp.breakYear !== null && (
            <line
              x1={xOf(cp.breakYear)}
              y1={padT}
              x2={xOf(cp.breakYear)}
              y2={padT + plotH}
              stroke="#dc2626"
              strokeDasharray="3 3"
            />
          )}
          <polyline fill="none" stroke="#0f766e" strokeWidth={2} points={pathStr} />
          <text x={padL} y={h - 6} className="axis-label">{minY}</text>
          <text x={padL + plotW - 28} y={h - 6} className="axis-label">{maxY}</text>
          <text x={4} y={yOf(0.95) + 4} className="axis-label">+0.95</text>
          <text x={4} y={yOf(-0.95) + 4} className="axis-label">-0.95</text>
        </svg>
      )}
    </section>
  );
};
