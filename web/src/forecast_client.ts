import { extractObservedPairs } from "./stats";
import type { AnnualObservation } from "./types";

export interface ConformalForecastPoint {
  year: number;
  actualPpm: number;
  predictedPpm: number;
  lower80Ppm: number;
  upper80Ppm: number;
  covered80: boolean;
}

export interface WalkForwardForecastSummary {
  dampingPhi: number;
  evalYearsCount: number;
  maePpm: number;
  rmsePpm: number;
  conformalRadiusPpm: number;
  empiricalCoverage80: number;
  points: ConformalForecastPoint[];
}

/**
 * Runs causal walk-forward Damped Holt trend forecasting + split-conformal bands
 * strictly across observed points (missing/censored years skipped without zero-fill).
 */
export function runClientDampedHoltConformal(
  series: AnnualObservation[],
  dampingPhi = 0.86,
  alpha = 0.42,
  beta = 0.14,
  holdoutYears = 14,
): WalkForwardForecastSummary | null {
  const pts = extractObservedPairs(series);
  const n = pts.length;
  if (n < 18) return null;

  const evalCount = Math.min(holdoutYears, Math.floor(n / 3));
  const splitStart = n - evalCount;

  const walkPreds: Array<{ year: number; actual: number; pred: number; err: number }> = [];
  for (let t = Math.max(8, splitStart - evalCount); t < n; t += 1) {
    let level = pts[0].ppm;
    let trend = pts[1].ppm - pts[0].ppm;
    for (let i = 1; i < t; i += 1) {
      const prevLvl = level;
      level = alpha * pts[i].ppm + (1 - alpha) * (level + dampingPhi * trend);
      trend = beta * (level - prevLvl) + (1 - beta) * dampingPhi * trend;
    }
    const yhat = Math.max(0, level + dampingPhi * trend);
    const act = pts[t].ppm;
    walkPreds.push({ year: pts[t].year, actual: act, pred: yhat, err: Math.abs(act - yhat) });
  }

  const mid = Math.max(4, walkPreds.length - evalCount);
  const calResids = walkPreds
    .slice(0, mid)
    .map((p) => p.err)
    .sort((a, b) => a - b);
  const qIdx = Math.min(calResids.length - 1, Math.floor(0.8 * calResids.length));
  const radius = calResids[qIdx] ?? 0;

  const evalRows = walkPreds.slice(mid);
  const points: ConformalForecastPoint[] = evalRows.map((row) => {
    const lo = Math.max(0, row.pred - radius);
    const hi = row.pred + radius;
    return {
      year: row.year,
      actualPpm: row.actual,
      predictedPpm: row.pred,
      lower80Ppm: lo,
      upper80Ppm: hi,
      covered80: row.actual >= lo && row.actual <= hi,
    };
  });

  const m = Math.max(points.length, 1);
  const mae = points.reduce((a, p) => a + Math.abs(p.actualPpm - p.predictedPpm), 0) / m;
  const rmse = Math.sqrt(
    points.reduce((a, p) => a + (p.actualPpm - p.predictedPpm) ** 2, 0) / m,
  );
  const cov = points.filter((p) => p.covered80).length / m;

  return {
    dampingPhi,
    evalYearsCount: points.length,
    maePpm: Number(mae.toFixed(5)),
    rmsePpm: Number(rmse.toFixed(5)),
    conformalRadiusPpm: Number(radius.toFixed(5)),
    empiricalCoverage80: Number(cov.toFixed(4)),
    points,
  };
}
