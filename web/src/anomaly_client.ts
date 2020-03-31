import type { SeriesQueryResponse } from "./types";

export interface HampelAnomalyRow {
  corpus: string;
  year: number;
  ppm: number;
  windowMedianPpm: number;
  madZScore: number;
  matchPerVolumeRatio: number;
  artifactWarning: boolean;
}

function median(vals: number[]): number {
  if (vals.length === 0) return 0;
  const s = [...vals].sort((a, b) => a - b);
  const m = Math.floor(s.length / 2);
  return s.length % 2 === 1 ? s[m] : 0.5 * (s[m - 1] + s[m]);
}

/** Hampel rolling-MAD outlier + volume concentration spike detector over Observed points. */
export function detectHampelAnomalies(
  seriesList: SeriesQueryResponse[],
  halfWindow = 4,
  zThreshold = 3.5,
  topLimit = 12,
): HampelAnomalyRow[] {
  const hits: HampelAnomalyRow[] = [];

  for (const res of seriesList) {
    const pts = res.series
      .filter((r) => r.status.status === "observed")
      .map((r) => {
        if (r.status.status !== "observed") throw new Error("unreachable");
        return {
          year: r.year,
          ppm: r.status.ppm,
          matches: r.status.match_count,
          volumes: r.status.volume_count,
        };
      });
    if (pts.length < halfWindow * 2 + 1) continue;

    for (let i = halfWindow; i < pts.length - halfWindow; i++) {
      const win = pts.slice(i - halfWindow, i + halfWindow + 1).map((p) => p.ppm);
      const med = median(win);
      const absDevs = win.map((v) => Math.abs(v - med));
      const mad = Math.max(1e-6, 1.4826 * median(absDevs));
      const z = (pts[i].ppm - med) / mad;
      const ratio = pts[i].matches / Math.max(1, pts[i].volumes);
      if (Math.abs(z) >= zThreshold) {
        hits.push({
          corpus: res.corpus,
          year: pts[i].year,
          ppm: pts[i].ppm,
          windowMedianPpm: med,
          madZScore: z,
          matchPerVolumeRatio: ratio,
          artifactWarning: ratio > 12.0,
        });
      }
    }
  }

  return hits
    .sort((a, b) => Math.abs(b.madZScore) - Math.abs(a.madZScore))
    .slice(0, topLimit);
}
