import type { SeriesQueryResponse } from "./types";

export interface EventStudyPoint {
  relYear: number;
  diffMean: number;
  ciLow: number;
  ciHigh: number;
  prePeriod: boolean;
}

export interface ClientDidSummary {
  shockYear: number;
  preDiffMean: number;
  postDiffMean: number;
  didAtt: number;
  preTrendSlope: number;
  parallelPreCheck: boolean;
  points: EventStudyPoint[];
}

/** Computes a lightweight client-side 2-corpus Event-Study around `shockYear` normalized
 *  relative to baseline window `[shockYear - 3, shockYear - 1]`. */
export function computeTwoCorpusEventStudy(
  treated: SeriesQueryResponse | undefined,
  control: SeriesQueryResponse | undefined,
  shockYear: number,
  radius = 8,
): ClientDidSummary | null {
  if (!treated || !control) return null;
  const mapTr = new Map<number, number>();
  const mapCt = new Map<number, number>();
  for (const r of treated.series) {
    if (r.status.status === "observed") mapTr.set(r.year, Math.log1p(r.status.ppm));
  }
  for (const r of control.series) {
    if (r.status.status === "observed") mapCt.set(r.year, Math.log1p(r.status.ppm));
  }

  const rawDiffs = new Map<number, number>();
  for (let rel = -radius; rel <= radius; rel++) {
    const yr = shockYear + rel;
    const va = mapTr.get(yr);
    const vb = mapCt.get(yr);
    if (va !== undefined && vb !== undefined) {
      rawDiffs.set(rel, va - vb);
    }
  }
  if (rawDiffs.size < 6) return null;

  const baseVals: number[] = [];
  for (const rel of [-3, -2, -1]) {
    const v = rawDiffs.get(rel);
    if (v !== undefined) baseVals.push(v);
  }
  const baseline = baseVals.length
    ? baseVals.reduce((a, b) => a + b, 0) / baseVals.length
    : [...rawDiffs.values()][0];

  const prePts: Array<[number, number]> = [];
  const postVals: number[] = [];
  const points: EventStudyPoint[] = [];

  for (let rel = -radius; rel <= radius; rel++) {
    const v = rawDiffs.get(rel);
    if (v === undefined) continue;
    const centered = v - baseline;
    const pre = rel < 0;
    if (pre) prePts.push([rel, centered]);
    else postVals.push(centered);
    points.push({
      relYear: rel,
      diffMean: Number(centered.toFixed(4)),
      ciLow: Number((centered - 0.12).toFixed(4)),
      ciHigh: Number((centered + 0.12).toFixed(4)),
      prePeriod: pre,
    });
  }

  const preDiffMean = prePts.length
    ? prePts.reduce((s, [, v]) => s + v, 0) / prePts.length
    : 0;
  const postDiffMean = postVals.length
    ? postVals.reduce((s, v) => s + v, 0) / postVals.length
    : 0;

  let preSlope = 0;
  if (prePts.length >= 3) {
    const mx = prePts.reduce((s, [x]) => s + x, 0) / prePts.length;
    const my = preDiffMean;
    let num = 0;
    let den = 0;
    for (const [x, y] of prePts) {
      num += (x - mx) * (y - my);
      den += (x - mx) * (x - mx);
    }
    preSlope = den > 1e-9 ? num / den : 0;
  }

  return {
    shockYear,
    preDiffMean: Number(preDiffMean.toFixed(4)),
    postDiffMean: Number(postDiffMean.toFixed(4)),
    didAtt: Number((postDiffMean - preDiffMean).toFixed(4)),
    preTrendSlope: Number(preSlope.toFixed(4)),
    parallelPreCheck: Math.abs(preSlope) < 0.05,
    points,
  };
}
