import { extractObservedPairs } from "./stats";
import type { AnnualObservation } from "./types";

export interface ClientItsFit {
  interventionYear: number;
  nObserved: number;
  preSlopePerDecade: number;
  levelJumpBeta2: number;
  slopeChangeBeta3PerDecade: number;
  cumulativeExcessPpm: number;
  counterfactualPoints: Array<{ year: number; observedPpm: number; counterfactualPpm: number; fittedPpm: number }>;
}

/**
 * Fits 4-parameter Segmented OLS Interrupted Time Series (ITS) model:
 * y_t = b0 + b1 * t + b2 * I(t >= t0) + b3 * max(t - t0, 0)
 */
export function fitClientInterruptedTimeSeries(
  series: AnnualObservation[],
  interventionYear: number,
): ClientItsFit | null {
  const pts = extractObservedPairs(series);
  const preCount = pts.filter((p) => p.year < interventionYear).length;
  const postCount = pts.filter((p) => p.year >= interventionYear).length;
  if (pts.length < 12 || preCount < 4 || postCount < 3) return null;

  // 4x4 normal equations X'X * b = X'y via Gaussian elimination with partial pivoting
  const A: number[][] = Array.from({ length: 4 }, () => Array(4).fill(0));
  const rhs: number[] = Array(4).fill(0);

  for (const p of pts) {
    const tDec = (p.year - interventionYear) / 10.0;
    const post = p.year >= interventionYear ? 1 : 0;
    const postT = post ? tDec : 0;
    const row = [1, tDec, post, postT];
    for (let i = 0; i < 4; i += 1) {
      rhs[i] += row[i] * p.ppm;
      for (let j = 0; j < 4; j += 1) {
        A[i][j] += row[i] * row[j];
      }
    }
  }
  for (let i = 0; i < 4; i += 1) A[i][i] += 1e-8;

  // Solve A * beta = rhs
  const aug = A.map((r, idx) => [...r, rhs[idx]]);
  for (let col = 0; col < 4; col += 1) {
    let piv = col;
    for (let r = col + 1; r < 4; r += 1) {
      if (Math.abs(aug[r][col]) > Math.abs(aug[piv][col])) piv = r;
    }
    [aug[col], aug[piv]] = [aug[piv], aug[col]];
    const diag = Math.abs(aug[col][col]) > 1e-12 ? aug[col][col] : 1e-12;
    for (let j = col; j <= 4; j += 1) aug[col][j] /= diag;
    for (let r = 0; r < 4; r += 1) {
      if (r === col) continue;
      const factor = aug[r][col];
      for (let j = col; j <= 4; j += 1) aug[r][j] -= factor * aug[col][j];
    }
  }
  const [b0, b1, b2, b3] = aug.map((r) => r[4]);

  let cumExcess = 0;
  const cfPts = pts.map((p) => {
    const tDec = (p.year - interventionYear) / 10.0;
    const post = p.year >= interventionYear ? 1 : 0;
    const cf = Math.max(0, b0 + b1 * tDec);
    const fit = Math.max(0, b0 + b1 * tDec + b2 * post + b3 * (post ? tDec : 0));
    if (post) cumExcess += p.ppm - cf;
    return {
      year: p.year,
      observedPpm: p.ppm,
      counterfactualPpm: Number(cf.toFixed(4)),
      fittedPpm: Number(fit.toFixed(4)),
    };
  });

  return {
    interventionYear,
    nObserved: pts.length,
    preSlopePerDecade: Number(b1.toFixed(4)),
    levelJumpBeta2: Number(b2.toFixed(4)),
    slopeChangeBeta3PerDecade: Number(b3.toFixed(4)),
    cumulativeExcessPpm: Number(cumExcess.toFixed(3)),
    counterfactualPoints: cfPts,
  };
}
