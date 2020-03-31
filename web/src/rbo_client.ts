import type { ZipfRankEntry } from "./types";

export interface RankedOverlapSummary {
  depth: number;
  persistenceP: number;
  rboScore: number;
  jaccard: number;
  sharedTerms: number;
  exclusiveA: string[];
  exclusiveB: string[];
}

/** Extrapolated Webber-Moffat-Zobel Rank-Biased Overlap on top Zipf entries of two corpora. */
export function computeZipfRbo(
  rowsA: ZipfRankEntry[],
  rowsB: ZipfRankEntry[],
  persistenceP = 0.9,
): RankedOverlapSummary {
  const listA = rowsA.map((r) => r.canonical);
  const listB = rowsB.map((r) => r.canonical);
  const dMax = Math.min(listA.length, listB.length);
  if (dMax === 0) {
    return {
      depth: 0,
      persistenceP,
      rboScore: 0,
      jaccard: 0,
      sharedTerms: 0,
      exclusiveA: [],
      exclusiveB: [],
    };
  }
  const seenA = new Set<string>();
  const seenB = new Set<string>();
  let rboSum = 0;

  for (let d = 1; d <= dMax; d++) {
    seenA.add(listA[d - 1]);
    seenB.add(listB[d - 1]);
    let inter = 0;
    for (const t of seenA) {
      if (seenB.has(t)) inter += 1;
    }
    rboSum += Math.pow(persistenceP, d - 1) * (inter / d);
  }
  let finalInter = 0;
  for (const t of seenA) {
    if (seenB.has(t)) finalInter += 1;
  }
  const rboScore = Math.max(
    0,
    Math.min(1, (1 - persistenceP) * rboSum + Math.pow(persistenceP, dMax) * (finalInter / dMax)),
  );

  const setA = new Set(listA);
  const setB = new Set(listB);
  const unionSize = new Set([...setA, ...setB]).size;
  let totalShared = 0;
  for (const t of setA) {
    if (setB.has(t)) totalShared += 1;
  }
  const exclusiveA = listA.filter((t) => !setB.has(t)).slice(0, 6);
  const exclusiveB = listB.filter((t) => !setA.has(t)).slice(0, 6);

  return {
    depth: dMax,
    persistenceP,
    rboScore,
    jaccard: unionSize > 0 ? totalShared / unionSize : 0,
    sharedTerms: totalShared,
    exclusiveA,
    exclusiveB,
  };
}
