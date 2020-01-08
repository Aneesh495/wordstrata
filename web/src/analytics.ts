import { extractObservedPairs } from "./stats";
import type { AnnualObservation, ZipfRankEntry } from "./types";

export interface ClientBreakPointResult {
  breakYear: number | null;
  deltaBic: number;
  slopeBeforePerDecade: number;
  slopeAfterPerDecade: number;
  isSignificant: boolean;
  cusumPath: Array<{ year: number; value: number }>;
  maxAbsCusum: number;
}

export interface LeadLagCorrelationPoint {
  lagYears: number;
  corrR: number;
  nPairs: number;
}

export interface ClientZipfFit {
  exponentAlpha: number;
  rSquared: number;
  points: Array<{ rank: number; term: string; logRank: number; logCount: number; fittedLogCount: number }>;
}

function fitLinearOls(xs: number[], ys: number[]): { slope: number; intercept: number; ssr: number } {
  const n = xs.length;
  if (n === 0) return { slope: 0, intercept: 0, ssr: 0 };
  if (n === 1) return { slope: 0, intercept: ys[0], ssr: 0 };
  const mx = xs.reduce((a, b) => a + b, 0) / n;
  const my = ys.reduce((a, b) => a + b, 0) / n;
  let num = 0;
  let den = 0;
  for (let i = 0; i < n; i += 1) {
    const dx = xs[i] - mx;
    num += dx * (ys[i] - my);
    den += dx * dx;
  }
  const slope = den > 1e-12 ? num / den : 0;
  const intercept = my - slope * mx;
  let ssr = 0;
  for (let i = 0; i < n; i += 1) {
    const e = ys[i] - (intercept + slope * xs[i]);
    ssr += e * e;
  }
  return { slope, intercept, ssr };
}

/**
 * Runs exact 1-break piecewise linear regression BIC selection and normalized OLS residual
 * CUSUM trajectory over strictly observed points (never zero-filling censored years).
 */
export function detectClientChangepoints(series: AnnualObservation[]): ClientBreakPointResult {
  const pts = extractObservedPairs(series);
  const n = pts.length;
  if (n < 12) {
    return {
      breakYear: null,
      deltaBic: 0,
      slopeBeforePerDecade: 0,
      slopeAfterPerDecade: 0,
      isSignificant: false,
      cusumPath: [],
      maxAbsCusum: 0,
    };
  }

  const xs = pts.map((p) => (p.year - pts[0].year) / 10.0);
  const ys = pts.map((p) => Math.log1p(Math.max(p.ppm, 0)));
  const fullFit = fitLinearOls(xs, ys);
  const bicNull = n * Math.log(Math.max(fullFit.ssr / n, 1e-12)) + 2 * Math.log(n);

  // Build standardized CUSUM trace from full linear model residuals
  const resids = xs.map((x, idx) => ys[idx] - (fullFit.intercept + fullFit.slope * x));
  const resVar = resids.reduce((a, e) => a + e * e, 0) / Math.max(n - 2, 1);
  const resSd = Math.sqrt(Math.max(resVar, 1e-12));
  let cum = 0;
  let maxAbs = 0;
  const cusumPath = pts.map((p, idx) => {
    cum += resids[idx];
    const scaled = cum / (resSd * Math.sqrt(n));
    maxAbs = Math.max(maxAbs, Math.abs(scaled));
    return { year: p.year, value: Number(scaled.toFixed(4)) };
  });

  const minSeg = 5;
  let bestBic = bicNull;
  let bestSplit = -1;
  let bestBeforeSlope = fullFit.slope;
  let bestAfterSlope = fullFit.slope;

  for (let cut = minSeg; cut <= n - minSeg; cut += 1) {
    const f1 = fitLinearOls(xs.slice(0, cut), ys.slice(0, cut));
    const f2 = fitLinearOls(xs.slice(cut), ys.slice(cut));
    const totSsr = f1.ssr + f2.ssr;
    const bicSeg = n * Math.log(Math.max(totSsr / n, 1e-12)) + 5 * Math.log(n);
    if (bicSeg < bestBic) {
      bestBic = bicSeg;
      bestSplit = cut;
      bestBeforeSlope = f1.slope;
      bestAfterSlope = f2.slope;
    }
  }

  const deltaBic = Number((bicNull - bestBic).toFixed(3));
  return {
    breakYear: bestSplit >= 0 ? pts[bestSplit].year : null,
    deltaBic,
    slopeBeforePerDecade: Number(bestBeforeSlope.toFixed(4)),
    slopeAfterPerDecade: Number(bestAfterSlope.toFixed(4)),
    isSignificant: bestSplit >= 0 && deltaBic >= 6.0,
    cusumPath,
    maxAbsCusum: Number(maxAbs.toFixed(4)),
  };
}

/**
 * Computes stationary annual log-differenced cross-correlation across lags [-maxLag..+maxLag].
 * Positive lag k indicates seriesA(t - k) aligns with seriesB(t) (A leads B by k years).
 */
export function computeStationaryLeadLagCcf(
  seriesA: AnnualObservation[],
  seriesB: AnnualObservation[],
  maxLag = 8,
): LeadLagCorrelationPoint[] {
  const mapA = new Map<number, number>();
  const mapB = new Map<number, number>();
  for (const r of seriesA) {
    if (r.status.status === "observed") mapA.set(r.year, Math.log1p(Math.max(r.status.ppm, 0)));
    else if (r.status.status === "measurable_zero") mapA.set(r.year, 0);
  }
  for (const r of seriesB) {
    if (r.status.status === "observed") mapB.set(r.year, Math.log1p(Math.max(r.status.ppm, 0)));
    else if (r.status.status === "measurable_zero") mapB.set(r.year, 0);
  }

  const diffA = new Map<number, number>();
  const diffB = new Map<number, number>();
  for (const [yr, v] of mapA.entries()) {
    const prev = mapA.get(yr - 1);
    if (prev !== undefined) diffA.set(yr, v - prev);
  }
  for (const [yr, v] of mapB.entries()) {
    const prev = mapB.get(yr - 1);
    if (prev !== undefined) diffB.set(yr, v - prev);
  }

  const out: LeadLagCorrelationPoint[] = [];
  for (let lag = -maxLag; lag <= maxLag; lag += 1) {
    const xs: number[] = [];
    const ys: number[] = [];
    for (const [yrB, db] of diffB.entries()) {
      const da = diffA.get(yrB - lag);
      if (da !== undefined) {
        xs.push(da);
        ys.push(db);
      }
    }
    if (xs.length < 6) {
      out.push({ lagYears: lag, corrR: 0, nPairs: xs.length });
      continue;
    }
    const mx = xs.reduce((a, b) => a + b, 0) / xs.length;
    const my = ys.reduce((a, b) => a + b, 0) / ys.length;
    let num = 0;
    let dx = 0;
    let dy = 0;
    for (let i = 0; i < xs.length; i += 1) {
      const ax = xs[i] - mx;
      const ay = ys[i] - my;
      num += ax * ay;
      dx += ax * ax;
      dy += ay * ay;
    }
    const den = Math.sqrt(dx * dy);
    const r = den > 1e-12 ? num / den : 0;
    out.push({ lagYears: lag, corrR: Number(r.toFixed(4)), nPairs: xs.length });
  }
  return out;
}

/**
 * Fits log10(count) = c - alpha * log10(rank) across ranked corpus entries.
 */
export function fitZipfPowerLaw(rows: ZipfRankEntry[]): ClientZipfFit | null {
  const valid = rows.filter((r) => r.rank > 0 && r.total_match_count > 0);
  if (valid.length < 5) return null;
  const xs = valid.map((r) => Math.log10(r.rank));
  const ys = valid.map((r) => Math.log10(r.total_match_count));
  const fit = fitLinearOls(xs, ys);
  const my = ys.reduce((a, b) => a + b, 0) / ys.length;
  const tss = ys.reduce((a, y) => a + (y - my) * (y - my), 0);
  const r2 = tss > 1e-12 ? Math.max(0, 1 - fit.ssr / tss) : 0;

  return {
    exponentAlpha: Number((-fit.slope).toFixed(4)),
    rSquared: Number(r2.toFixed(4)),
    points: valid.map((r, i) => ({
      rank: r.rank,
      term: r.canonical,
      logRank: Number(xs[i].toFixed(4)),
      logCount: Number(ys[i].toFixed(4)),
      fittedLogCount: Number((fit.intercept + fit.slope * xs[i]).toFixed(4)),
    })),
  };
}
