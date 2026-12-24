import React from "react";
import { computeRollingIqrEnvelope, computeSenTrend, estimateLag1Autocorr, summarizeByEra } from "../stats";
import type { SeriesQueryResponse } from "../types";

interface Props {
  seriesResult: SeriesQueryResponse | undefined;
}

export const CohortSurvivalPanel: React.FC<Props> = ({ seriesResult }) => {
  if (!seriesResult) {
    return null;
  }

  const envelope = computeRollingIqrEnvelope(seriesResult.series, 4);
  const sen = computeSenTrend(seriesResult.series);
  const rho1 = estimateLag1Autocorr(seriesResult.series);
  const eras = summarizeByEra(seriesResult.series);

  const width = 620;
  const height = 180;
  const padL = 46;
  const padR = 16;
  const padT = 18;
  const padB = 26;
  const plotW = width - padL - padR;
  const plotH = height - padT - padB;

  const minY = envelope.length > 0 ? envelope[0].year : seriesResult.summary.start_year;
  const maxY = envelope.length > 0 ? envelope[envelope.length - 1].year : seriesResult.summary.end_year;
  const ySpan = Math.max(maxY - minY, 1);
  const maxVal = Math.max(...envelope.map((e) => e.q75), 1e-3);

  const xOf = (yr: number) => padL + ((yr - minY) / ySpan) * plotW;
  const yOf = (val: number) => padT + plotH - (val / maxVal) * plotH;

  // Build SVG polygon for Q25..Q75 band
  const upperPts = envelope.map((p) => `${xOf(p.year).toFixed(1)},${yOf(p.q75).toFixed(1)}`);
  const lowerPts = [...envelope].reverse().map((p) => `${xOf(p.year).toFixed(1)},${yOf(p.q25).toFixed(1)}`);
  const medLine = envelope.map((p) => `${xOf(p.year).toFixed(1)},${yOf(p.median).toFixed(1)}`).join(" ");

  return (
    <section className="panel-card" aria-label="Era summary and rolling distribution envelope">
      <div className="card-header">
        <div>
          <h3>Rolling IQR Envelope &amp; Nonparametric Era Diagnostic (<code>{seriesResult.corpus}</code>)</h3>
          <p className="meta-line">
            {sen
              ? `Theil-Sen slope: ${sen.slopePpmPerDecade >= 0 ? "+" : ""}${sen.slopePpmPerDecade.toFixed(4)} ppm/decade (Kendall tau=${sen.mannKendallTau}, z=${sen.zScore}, n=${sen.nObserved} observed)`
              : "Insufficient observed years for Theil-Sen slope"}
            {rho1 !== null ? ` | Lag-1 autocorr r=${rho1}` : ""}
          </p>
        </div>
      </div>

      {envelope.length >= 2 ? (
        <svg viewBox={`0 0 ${width} ${height}`} className="sub-svg" role="img" aria-label="Rolling median and interquartile envelope">
          <line x1={padL} y1={padT + plotH} x2={padL + plotW} y2={padT + plotH} stroke="#94a3b8" />
          <line x1={padL} y1={padT} x2={padL} y2={padT + plotH} stroke="#94a3b8" />
          <polygon fill="rgba(37, 99, 235, 0.16)" points={[...upperPts, ...lowerPts].join(" ")} />
          <polyline fill="none" stroke="#1d4ed8" strokeWidth={2} points={medLine} />
          <text x={padL} y={height - 6} className="axis-label">{minY}</text>
          <text x={padL + plotW - 30} y={height - 6} className="axis-label">{maxY}</text>
          <text x={4} y={padT + 10} className="axis-label">{maxVal.toFixed(2)}</text>
        </svg>
      ) : (
        <p className="meta-line">Fewer than two observed years available for rolling IQR envelope.</p>
      )}

      <div className="table-scroll">
        <table className="data-table">
          <thead>
            <tr>
              <th>Era Window</th>
              <th>Observed Yrs</th>
              <th>Censored (&le;40)</th>
              <th>Unavailable</th>
              <th>Mean PPM</th>
              <th>Median PPM</th>
              <th>Trough PPM (Yr)</th>
              <th>Peak PPM (Yr)</th>
            </tr>
          </thead>
          <tbody>
            {eras.map((e) => (
              <tr key={e.eraLabel}>
                <td>{e.eraLabel}</td>
                <td>{e.observedYears}</td>
                <td>{e.censoredYears}</td>
                <td>{e.unavailableYears}</td>
                <td>{e.meanPpm !== null ? e.meanPpm.toFixed(3) : "none"}</td>
                <td>{e.medianPpm !== null ? e.medianPpm.toFixed(3) : "none"}</td>
                <td>{e.troughPpm !== null ? `${e.troughPpm.toFixed(3)} (${e.troughYear})` : "none"}</td>
                <td>{e.peakPpm !== null ? `${e.peakPpm.toFixed(3)} (${e.peakYear})` : "none"}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  );
};
