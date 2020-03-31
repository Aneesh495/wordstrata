import type { SeriesQueryResponse } from "./types";

export interface RegisterConcentrations {
  corpus: string;
  observedCount: number;
  meanPpm: number;
  giniConcentration: number;
  herfindahlHhi: number;
  coefficientOfVariation: number;
}

/** Computes temporal Gini inequality, Herfindahl HHI, and CV over Observed annual rates. */
export function computeTemporalConcentration(res: SeriesQueryResponse): RegisterConcentrations {
  const vals = res.series
    .filter((r) => r.status.status === "observed" && r.status.ppm >= 0)
    .map((r) => (r.status.status === "observed" ? r.status.ppm : 0))
    .sort((a, b) => a - b);

  const n = vals.length;
  if (n === 0) {
    return {
      corpus: res.corpus,
      observedCount: 0,
      meanPpm: 0,
      giniConcentration: 0,
      herfindahlHhi: 0,
      coefficientOfVariation: 0,
    };
  }

  const total = vals.reduce((s, v) => s + v, 0);
  const meanPpm = total / n;
  if (total <= 1e-12) {
    return {
      corpus: res.corpus,
      observedCount: n,
      meanPpm: 0,
      giniConcentration: 0,
      herfindahlHhi: 0,
      coefficientOfVariation: 0,
    };
  }

  let giniNum = 0;
  let hhi = 0;
  let sqDiff = 0;
  for (let i = 0; i < n; i++) {
    giniNum += (2 * (i + 1) - n - 1) * vals[i];
    const share = vals[i] / total;
    hhi += share * share;
    sqDiff += (vals[i] - meanPpm) * (vals[i] - meanPpm);
  }
  const giniConcentration = Math.max(0, Math.min(1, giniNum / (n * total)));
  const coefficientOfVariation = Math.sqrt(sqDiff / n) / meanPpm;

  return {
    corpus: res.corpus,
    observedCount: n,
    meanPpm,
    giniConcentration,
    herfindahlHhi: hhi,
    coefficientOfVariation,
  };
}
