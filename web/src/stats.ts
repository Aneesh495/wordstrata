import type { AnnualObservation, SeriesQueryResponse } from "./types";

export interface EraBucketSummary {
  eraLabel: string;
  startYear: number;
  endYear: number;
  observedYears: number;
  censoredYears: number;
  unavailableYears: number;
  meanPpm: number | null;
  medianPpm: number | null;
  peakPpm: number | null;
  peakYear: number | null;
  troughPpm: number | null;
  troughYear: number | null;
}

export interface SenTrendSummary {
  slopePpmPerDecade: number;
  interceptAtStart: number;
  mannKendallTau: number;
  zScore: number;
  nObserved: number;
}

export interface RollingEnvelopePoint {
  year: number;
  median: number;
  q25: number;
  q75: number;
}

const DEFAULT_ERAS: Array<{ label: string; start: number; end: number }> = [
  { label: "Early Print (1800-1859)", start: 1800, end: 1859 },
  { label: "Industrial (1860-1919)", start: 1860, end: 1919 },
  { label: "Mid-Century (1920-1969)", start: 1920, end: 1969 },
  { label: "Contemporary (1970-2019)", start: 1970, end: 2019 },
];

export function extractObservedPairs(series: AnnualObservation[]): Array<{ year: number; ppm: number }> {
  const out: Array<{ year: number; ppm: number }> = [];
  for (const row of series) {
    if (row.status.status === "observed") {
      out.push({ year: row.year, ppm: row.status.ppm });
    } else if (row.status.status === "measurable_zero") {
      out.push({ year: row.year, ppm: 0.0 });
    }
  }
  out.sort((a, b) => a.year - b.year);
  return out;
}

function quantileSorted(sorted: number[], q: number): number {
  if (sorted.length === 0) return 0;
  if (sorted.length === 1) return sorted[0];
  const pos = q * (sorted.length - 1);
  const lo = Math.floor(pos);
  const hi = Math.ceil(pos);
  if (lo === hi) return sorted[lo];
  const frac = pos - lo;
  return sorted[lo] * (1 - frac) + sorted[hi] * frac;
}

/**
 * Computes exact Theil-Sen median slope per decade and Mann-Kendall S-statistic Z
 * across strictly observed (never zero-filled censored) annual observations.
 */
export function computeSenTrend(series: AnnualObservation[]): SenTrendSummary | null {
  const pts = extractObservedPairs(series);
  const n = pts.length;
  // One observed value per year is required by the distinct-time null.
  if (n < 4 || pts.some((p,i) => i > 0 && p.year === pts[i-1].year)) return null;

  const slopes: number[] = [];
  let concordant = 0;
  let discordant = 0;

  for (let i = 0; i < n; i += 1) {
    for (let j = i + 1; j < n; j += 1) {
      const dt = pts[j].year - pts[i].year;
      if (dt <= 0) continue;
      slopes.push(((pts[j].ppm - pts[i].ppm) / dt) * 10.0);
      if (pts[j].ppm > pts[i].ppm) concordant += 1;
      else if (pts[j].ppm < pts[i].ppm) discordant += 1;
    }
  }
  if (slopes.length === 0) return null;
  slopes.sort((a, b) => a - b);
  const slopeDec = quantileSorted(slopes, 0.5);

  const sStat = concordant - discordant;
  const denomPairs = (n * (n - 1)) / 2;
  // Tied observed values contribute no ordering information. Correct the
  // variance of S for each tie group under the usual distinct-time null.
  const tieCounts = new Map<number, number>();
  for (const row of pts) tieCounts.set(row.ppm, (tieCounts.get(row.ppm) ?? 0) + 1);
  let tiedVariance = 0;
  for (const count of tieCounts.values()) tiedVariance += count * (count - 1) * (2 * count + 5);
  const varS = (n * (n - 1) * (2 * n + 5) - tiedVariance) / 18;
  let z = 0;
  if (varS > 0) {
    if (sStat > 0) z = (sStat - 1) / Math.sqrt(varS);
    else if (sStat < 0) z = (sStat + 1) / Math.sqrt(varS);
  }
  // The separate-median intercept uses the same median convention for time
  // and values. Choosing the upper middle year biases even-sized series.
  const medYear = quantileSorted(pts.map((p) => p.year), 0.5);
  const medVal = quantileSorted([...pts.map((p) => p.ppm)].sort((a, b) => a - b), 0.5);
  const intercept = medVal - (slopeDec / 10.0) * (medYear - pts[0].year);

  return {
    slopePpmPerDecade: Number(slopeDec.toFixed(5)),
    interceptAtStart: Number(intercept.toFixed(5)),
    mannKendallTau: Number((sStat / denomPairs).toFixed(4)),
    zScore: Number(z.toFixed(4)),
    nObserved: n,
  };
}

/**
 * Computes rolling centered Q25 / Median / Q75 envelope strictly over observed points
 * in `[year - halfWindow, year + halfWindow]`. Does not interpolate across missing gaps.
 */
export function computeRollingIqrEnvelope(
  series: AnnualObservation[],
  halfWindowYears = 4,
): RollingEnvelopePoint[] {
  const byYear = new Map<number, number>();
  for (const obs of series) {
    if (obs.status.status === "observed") byYear.set(obs.year, obs.status.ppm);
    else if (obs.status.status === "measurable_zero") byYear.set(obs.year, 0);
  }
  const out: RollingEnvelopePoint[] = [];
  const sortedYears = [...byYear.keys()].sort((a, b) => a - b);
  for (const yr of sortedYears) {
    const vals: number[] = [];
    for (let y = yr - halfWindowYears; y <= yr + halfWindowYears; y += 1) {
      const v = byYear.get(y);
      if (v !== undefined) vals.push(v);
    }
    vals.sort((a, b) => a - b);
    out.push({
      year: yr,
      q25: quantileSorted(vals, 0.25),
      median: quantileSorted(vals, 0.5),
      q75: quantileSorted(vals, 0.75),
    });
  }
  return out;
}

/**
 * Summarizes an annual series into fixed historical eras, keeping observed,
 * censored, and unavailable year counts strictly segregated.
 */
export function summarizeByEra(
  series: AnnualObservation[],
  eras = DEFAULT_ERAS,
): EraBucketSummary[] {
  return eras.map((era) => {
    const sub = series.filter((s) => s.year >= era.start && s.year <= era.end);
    let obsCount = 0;
    let censCount = 0;
    let unavailCount = 0;
    const ppms: number[] = [];
    let peakPpm: number | null = null;
    let peakYear: number | null = null;
    let troughPpm: number | null = null;
    let troughYear: number | null = null;
    const retain = (value: number, year: number) => {
      ppms.push(value);
      if (peakPpm === null || value > peakPpm || (value === peakPpm && year < peakYear!)) {
        peakPpm = value; peakYear = year;
      }
      if (troughPpm === null || value < troughPpm || (value === troughPpm && year < troughYear!)) {
        troughPpm = value; troughYear = year;
      }
    };

    for (const row of sub) {
      if (row.status.status === "observed") {
        obsCount += 1;
        retain(row.status.ppm, row.year);
      } else if (row.status.status === "measurable_zero") {
        obsCount += 1;
        retain(0, row.year);
      } else if (row.status.status === "censored_below_threshold") {
        censCount += 1;
      } else {
        unavailCount += 1;
      }
    }
    const sorted = [...ppms].sort((a, b) => a - b);
    const meanPpm = ppms.length > 0 ? ppms.reduce((a, b) => a + b, 0) / ppms.length : null;
    const medianPpm = sorted.length > 0 ? quantileSorted(sorted, 0.5) : null;
    return {
      eraLabel: era.label,
      startYear: era.start,
      endYear: era.end,
      observedYears: obsCount,
      censoredYears: censCount,
      unavailableYears: unavailCount,
      meanPpm,
      medianPpm,
      peakPpm,
      peakYear,
      troughPpm,
      troughYear,
    };
  });
}

export function estimateLag1Autocorr(series: AnnualObservation[]): number | null {
  const pts = extractObservedPairs(series);
  if (pts.length < 6 || pts.some((p,i) => i > 0 && p.year === pts[i-1].year)) return null;
  const pairs: Array<[number, number]> = [];
  for (let i = 1; i < pts.length; i += 1) {
    if (pts[i].year === pts[i - 1].year + 1) {
      pairs.push([pts[i - 1].ppm, pts[i].ppm]);
    }
  }
  if (pairs.length < 5) return null;
  const xs = pairs.map((p) => p[0]);
  const ys = pairs.map((p) => p[1]);
  // Pearson correlation is scale-invariant. Normalize each translated
  // series before centering and forming squared residuals; a fixed absolute
  // denominator cutoff wrongly classifies small but varying series as flat.
  const centered = (values: number[]): number[] => {
    let shifted = values.map(value => value - values[0]);
    if (shifted.some(value => !Number.isFinite(value))) {
      const rawScale = values.reduce((scale, value) => Math.max(scale, Math.abs(value)), 0);
      shifted = values.map(value => value / rawScale - values[0] / rawScale);
    }
    const scale = shifted.reduce((max, value) => Math.max(max, Math.abs(value)), 0);
    if (scale === 0) return shifted;
    const normalized = shifted.map(value => value / scale);
    const mean = normalized.reduce((sum, value) => sum + value, 0) / normalized.length;
    return normalized.map(value => value - mean);
  };
  const a = centered(xs), b = centered(ys);
  let num = 0;
  let dx = 0;
  let dy = 0;
  for (let i = 0; i < pairs.length; i += 1) {
    num += a[i] * b[i];
    dx += a[i] * a[i];
    dy += b[i] * b[i];
  }
  const den = Math.sqrt(dx) * Math.sqrt(dy);
  return den > 0 ? Number(Math.max(-1, Math.min(1, num / den)).toFixed(4)) : 0;
}

export function totalQueryLatencyMicros(results: SeriesQueryResponse[]): number {
  return results.reduce((acc, r) => acc + r.cost.elapsed_micros, 0);
}
