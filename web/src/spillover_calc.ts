import type { SeriesQueryResponse } from "./types";

export interface GrangerEdge {
  sourceCorpus: string;
  targetCorpus: string;
  nPairs: number;
  fStat: number;
  deltaR2: number;
  approxPValue: number;
  significant: boolean;
}

export interface SpilloverSummary {
  edges: GrangerEdge[];
  netTransmitterByCorpus: Array<{
    corpus: string;
    outgoingAvgF: number;
    incomingAvgF: number;
    netFlow: number;
  }>;
}

function observedLogMap(res: SeriesQueryResponse): Map<number, number> {
  const mp = new Map<number, number>();
  for (const row of res.series) {
    if (row.status.status === "observed") {
      mp.set(row.year, Math.log1p(Math.max(0, row.status.ppm)));
    }
  }
  return mp;
}

function solveLinearSystem(A: number[][], b: number[]): number[] | null {
  const n = A.length;
  const aug = A.map((row, idx) => [...row, b[idx]]);
  for (let col = 0; col < n; col++) {
    let pivot = col;
    for (let r = col + 1; r < n; r++) {
      if (Math.abs(aug[r][col]) > Math.abs(aug[pivot][col])) {
        pivot = r;
      }
    }
    if (Math.abs(aug[pivot][col]) < 1e-12) return null;
    [aug[col], aug[pivot]] = [aug[pivot], aug[col]];
    const div = aug[col][col];
    for (let c = col; c <= n; c++) aug[col][c] /= div;
    for (let r = 0; r < n; r++) {
      if (r === col) continue;
      const factor = aug[r][col];
      for (let c = col; c <= n; c++) {
        aug[r][c] -= factor * aug[col][c];
      }
    }
  }
  return aug.map((row) => row[n]);
}

function olsSse(X: number[][], y: number[]): { sse: number; tss: number } {
  const n = y.length;
  const k = X[0].length;
  const XtX: number[][] = Array.from({ length: k }, () => Array(k).fill(0));
  const Xty: number[] = Array(k).fill(0);
  for (let i = 0; i < n; i++) {
    for (let a = 0; a < k; a++) {
      Xty[a] += X[i][a] * y[i];
      for (let b = 0; b < k; b++) {
        XtX[a][b] += X[i][a] * X[i][b];
      }
    }
  }
  for (let d = 0; d < k; d++) XtX[d][d] += 1e-8;
  const beta = solveLinearSystem(XtX, Xty);
  const meanY = y.reduce((s, v) => s + v, 0) / Math.max(1, n);
  const tss = y.reduce((s, v) => s + (v - meanY) * (v - meanY), 0);
  if (!beta) return { sse: tss, tss };
  let sse = 0;
  for (let i = 0; i < n; i++) {
    let pred = 0;
    for (let a = 0; a < k; a++) pred += X[i][a] * beta[a];
    const r = y[i] - pred;
    sse += r * r;
  }
  return { sse, tss };
}

/** Upper chi2(1) normal tail p-value approximation cleanly valid for lag-1 Granger F(1, df). */
function approxChi2Df1PValue(stat: number): number {
  const z = Math.sqrt(Math.max(0, stat));
  const t = 1 / (1 + 0.2316419 * z);
  const poly =
    t *
    (0.31938153 +
      t * (-0.356563782 + t * (1.781477937 + t * (-1.821255978 + t * 1.330274429))));
  const p = 2 * 0.3989422804014327 * Math.exp(-0.5 * z * z) * poly;
  return Math.max(0, Math.min(1, p));
}

export function computeGrangerPair(
  srcVals: number[],
  tgtVals: number[],
  sourceCorpus: string,
  targetCorpus: string,
): GrangerEdge | null {
  if (srcVals.length !== tgtVals.length || srcVals.length < 12) return null;
  const dSrc: number[] = [];
  const dTgt: number[] = [];
  for (let i = 1; i < srcVals.length; i++) {
    dSrc.push(srcVals[i] - srcVals[i - 1]);
    dTgt.push(tgtVals[i] - tgtVals[i - 1]);
  }
  const xRestr: number[][] = [];
  const xFull: number[][] = [];
  const yVec: number[] = [];
  for (let i = 1; i < dTgt.length; i++) {
    xRestr.push([1, dTgt[i - 1]]);
    xFull.push([1, dTgt[i - 1], dSrc[i - 1]]);
    yVec.push(dTgt[i]);
  }
  if (yVec.length < 8) return null;
  const r0 = olsSse(xRestr, yVec);
  const r1 = olsSse(xFull, yVec);
  const df2 = yVec.length - 3;
  const denom = Math.max(1e-12, r1.sse / Math.max(1, df2));
  const fStat = Math.max(0, (r0.sse - r1.sse) / denom);
  const tssSafe = Math.max(1e-12, r1.tss);
  const deltaR2 = Math.max(0, (r0.sse - r1.sse) / tssSafe);
  const pVal = approxChi2Df1PValue(fStat);

  return {
    sourceCorpus,
    targetCorpus,
    nPairs: yVec.length,
    fStat,
    deltaR2,
    approxPValue: pVal,
    significant: pVal < 0.05,
  };
}

export function analyzeCorpusSpillovers(results: SeriesQueryResponse[]): SpilloverSummary {
  const edges: GrangerEdge[] = [];
  const maps = results.map((r) => ({ corpus: r.corpus, map: observedLogMap(r) }));

  for (let i = 0; i < maps.length; i++) {
    for (let j = 0; j < maps.length; j++) {
      if (i === j) continue;
      const a = maps[i];
      const b = maps[j];
      const commonYrs = [...a.map.keys()].filter((y) => b.map.has(y)).sort((x, y) => x - y);
      if (commonYrs.length < 12) continue;
      const va = commonYrs.map((y) => a.map.get(y) ?? 0);
      const vb = commonYrs.map((y) => b.map.get(y) ?? 0);
      const edge = computeGrangerPair(va, vb, a.corpus, b.corpus);
      if (edge) edges.push(edge);
    }
  }

  const netTransmitterByCorpus = maps.map(({ corpus }) => {
    const out = edges.filter((e) => e.sourceCorpus === corpus);
    const inc = edges.filter((e) => e.targetCorpus === corpus);
    const outgoingAvgF = out.length ? out.reduce((s, e) => s + e.fStat, 0) / out.length : 0;
    const incomingAvgF = inc.length ? inc.reduce((s, e) => s + e.fStat, 0) / inc.length : 0;
    return {
      corpus,
      outgoingAvgF,
      incomingAvgF,
      netFlow: outgoingAvgF - incomingAvgF,
    };
  });

  return { edges, netTransmitterByCorpus };
}
