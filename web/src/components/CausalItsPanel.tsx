import React, { useMemo, useState } from "react";
import { fitClientInterruptedTimeSeries } from "../its_calc";
import type { SeriesQueryResponse } from "../types";

interface Props {
  seriesResult: SeriesQueryResponse | undefined;
}

export const CausalItsPanel: React.FC<Props> = ({ seriesResult }) => {
  const [interventionYear, setInterventionYear] = useState(1950);

  const its = useMemo(
    () => (seriesResult ? fitClientInterruptedTimeSeries(seriesResult.series, interventionYear) : null),
    [seriesResult, interventionYear],
  );

  if (!seriesResult) return null;

  const w = 520;
  const h = 180;
  const padL = 44;
  const padR = 14;
  const padT = 18;
  const padB = 26;
  const plotW = w - padL - padR;
  const plotH = h - padT - padB;

  const pts = its?.counterfactualPoints ?? [];
  const minY = pts.length > 0 ? pts[0].year : seriesResult.summary.start_year;
  const maxY = pts.length > 0 ? pts[pts.length - 1].year : seriesResult.summary.end_year;
  const spanY = Math.max(maxY - minY, 1);
  const maxV = pts.length > 0
    ? Math.max(...pts.map((p) => Math.max(p.observedPpm, p.counterfactualPpm, p.fittedPpm)), 1e-3)
    : 1;

  const xOf = (yr: number) => padL + ((yr - minY) / spanY) * plotW;
  const yOf = (val: number) => padT + plotH - (val / maxV) * plotH;

  const obsLine = pts.map((p) => `${xOf(p.year).toFixed(1)},${yOf(p.observedPpm).toFixed(1)}`).join(" ");
  const cfLine = pts.map((p) => `${xOf(p.year).toFixed(1)},${yOf(p.counterfactualPpm).toFixed(1)}`).join(" ");
  const fitLine = pts.map((p) => `${xOf(p.year).toFixed(1)},${yOf(p.fittedPpm).toFixed(1)}`).join(" ");

  return (
    <section className="panel-card" aria-label="Interrupted Time Series counterfactual workbench">
      <div className="card-header">
        <div>
          <h3>Interrupted Time Series Counterfactual (<code>{seriesResult.corpus}</code>)</h3>
          {its ? (
            <p className="meta-line">
              Break={its.interventionYear} | Step beta2={its.levelJumpBeta2 >= 0 ? "+" : ""}{its.levelJumpBeta2.toFixed(3)} ppm |{" "}
              Slope shift={its.slopeChangeBeta3PerDecade >= 0 ? "+" : ""}{its.slopeChangeBeta3PerDecade.toFixed(3)}/dec |{" "}
              Cum excess={its.cumulativeExcessPpm.toFixed(1)} ppm-yr
            </p>
          ) : (
            <p className="meta-line">Adjust intervention year within observed range to fit segmented counterfactual.</p>
          )}
        </div>
        <label className="legend-chip">
          <span>t0={interventionYear}</span>
          <input
            type="range"
            min={Math.max(1820, seriesResult.summary.start_year + 10)}
            max={Math.min(2005, seriesResult.summary.end_year - 10)}
            value={interventionYear}
            onChange={(e) => setInterventionYear(Number(e.target.value))}
          />
        </label>
      </div>

      {pts.length >= 2 && (
        <>
          <svg viewBox={`0 0 ${w} ${h}`} className="sub-svg" role="img" aria-label="ITS observed vs counterfactual SVG">
            <line x1={padL} y1={padT + plotH} x2={padL + plotW} y2={padT + plotH} stroke="#94a3b8" />
            <line x1={padL} y1={padT} x2={padL} y2={padT + plotH} stroke="#94a3b8" />
            <line x1={xOf(interventionYear)} y1={padT} x2={xOf(interventionYear)} y2={padT + plotH} stroke="#dc2626" strokeDasharray="3 3" />
            <polyline fill="none" stroke="#94a3b8" strokeWidth={1.6} strokeDasharray="5 3" points={cfLine} />
            <polyline fill="none" stroke="#2563eb" strokeWidth={1.8} points={fitLine} />
            <polyline fill="none" stroke="#0f172a" strokeWidth={1.5} opacity="0.65" points={obsLine} />
            <text x={padL} y={h - 6} className="axis-label">{minY}</text>
            <text x={padL + plotW - 28} y={h - 6} className="axis-label">{maxY}</text>
            <text x={4} y={padT + 10} className="axis-label">{maxV.toFixed(1)}</text>
          </svg>
          <div className="legend-row">
            <span className="legend-chip">
              <span className="swatch" style={{ background: "#0f172a" }} /> Observed
            </span>
            <span className="legend-chip">
              <span className="swatch" style={{ background: "#2563eb" }} /> Segmented Fit
            </span>
            <span className="legend-chip">
              <span className="swatch" style={{ background: "#94a3b8" }} /> Pre-Trend Counterfactual
            </span>
          </div>
        </>
      )}
    </section>
  );
};
