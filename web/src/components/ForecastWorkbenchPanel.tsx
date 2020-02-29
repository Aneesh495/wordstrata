import React, { useMemo, useState } from "react";
import { runClientDampedHoltConformal } from "../forecast_client";
import type { SeriesQueryResponse } from "../types";

interface Props {
  seriesResult: SeriesQueryResponse | undefined;
}

export const ForecastWorkbenchPanel: React.FC<Props> = ({ seriesResult }) => {
  const [phi, setPhi] = useState(0.86);

  const forecast = useMemo(
    () => (seriesResult ? runClientDampedHoltConformal(seriesResult.series, phi, 0.42, 0.14, 14) : null),
    [seriesResult, phi],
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

  const pts = forecast?.points ?? [];
  const minY = pts.length > 0 ? pts[0].year : seriesResult.summary.start_year;
  const maxY = pts.length > 0 ? pts[pts.length - 1].year : seriesResult.summary.end_year;
  const spanY = Math.max(maxY - minY, 1);
  const maxV = pts.length > 0 ? Math.max(...pts.map((p) => Math.max(p.upper80Ppm, p.actualPpm)), 1e-3) : 1;

  const xOf = (yr: number) => padL + ((yr - minY) / spanY) * plotW;
  const yOf = (val: number) => padT + plotH - (val / maxV) * plotH;

  const bandPoly =
    pts.length >= 2
      ? [
          ...pts.map((p) => `${xOf(p.year).toFixed(1)},${yOf(p.upper80Ppm).toFixed(1)}`),
          ...[...pts].reverse().map((p) => `${xOf(p.year).toFixed(1)},${yOf(p.lower80Ppm).toFixed(1)}`),
        ].join(" ")
      : "";
  const actualLine = pts.map((p) => `${xOf(p.year).toFixed(1)},${yOf(p.actualPpm).toFixed(1)}`).join(" ");
  const predLine = pts.map((p) => `${xOf(p.year).toFixed(1)},${yOf(p.predictedPpm).toFixed(1)}`).join(" ");

  return (
    <section className="panel-card" aria-label="Causal walk-forward Damped Holt conformal forecast">
      <div className="card-header">
        <div>
          <h3>Walk-Forward Damped Holt &amp; Conformal Holdout (<code>{seriesResult.corpus}</code>)</h3>
          {forecast ? (
            <p className="meta-line">
              MAE: {forecast.maePpm.toFixed(4)} ppm | RMSE: {forecast.rmsePpm.toFixed(4)} ppm | Conformal 80% coverage:{" "}
              <strong>{(forecast.empiricalCoverage80 * 100).toFixed(1)}%</strong> ({forecast.evalYearsCount} yrs)
            </p>
          ) : (
            <p className="meta-line">Need &ge;18 observed points for walk-forward holdout evaluation.</p>
          )}
        </div>
        <label className="legend-chip">
          <span>Damping phi={phi.toFixed(2)}</span>
          <input
            type="range"
            min={0.6}
            max={0.98}
            step={0.02}
            value={phi}
            onChange={(e) => setPhi(Number(e.target.value))}
          />
        </label>
      </div>

      {pts.length >= 2 && (
        <>
          <svg viewBox={`0 0 ${w} ${h}`} className="sub-svg" role="img" aria-label="Walk-forward conformal forecast fan chart">
            <line x1={padL} y1={padT + plotH} x2={padL + plotW} y2={padT + plotH} stroke="#94a3b8" />
            <line x1={padL} y1={padT} x2={padL} y2={padT + plotH} stroke="#94a3b8" />
            <polygon fill="rgba(22, 163, 74, 0.18)" points={bandPoly} />
            <polyline fill="none" stroke="#16a34a" strokeWidth={2} strokeDasharray="4 2" points={predLine} />
            <polyline fill="none" stroke="#0f172a" strokeWidth={2} points={actualLine} />
            <text x={padL} y={h - 6} className="axis-label">{minY}</text>
            <text x={padL + plotW - 28} y={h - 6} className="axis-label">{maxY}</text>
            <text x={4} y={padT + 10} className="axis-label">{maxV.toFixed(2)}</text>
          </svg>
          <div className="legend-row">
            <span className="legend-chip">
              <span className="swatch" style={{ background: "#0f172a" }} /> Actual Observed
            </span>
            <span className="legend-chip">
              <span className="swatch" style={{ background: "#16a34a" }} /> 1-Step Causal Forecast &amp; 80% Conformal Band
            </span>
          </div>
        </>
      )}
    </section>
  );
};
