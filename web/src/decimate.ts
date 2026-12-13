import type {
  AnnualObservation,
  MetricMode,
  ObservationStatus,
  SeriesQueryResponse,
} from "./types";

export interface NumericPoint {
  year: number;
  value: number;
  obs: AnnualObservation;
}

export interface BandRange {
  startYear: number;
  endYear: number;
  kind: "censored" | "unavailable";
  upperBoundPpm?: number | null;
  reason?: string;
}

export interface DecimatedSeries {
  segments: NumericPoint[][];
  bands: BandRange[];
  changePoints: number[];
}

export function extractMetric(status: ObservationStatus, mode: MetricMode): number | null {
  if (status.status === "observed") {
    switch (mode) {
      case "ppm":
        return status.ppm;
      case "raw_match":
        return status.match_count;
      case "doc_rate_ppm":
        return status.doc_rate_ppm;
      case "volume_count":
        return status.volume_count;
    }
  }
  if (status.status === "measurable_zero") {
    return 0;
  }
  return null;
}

/**
 * Splits observations into contiguous observed/measurable-zero segments without EVER bridging
 * across censored or unavailable years, and records explicit censored/unavailable bands.
 * When a contiguous segment exceeds `maxPointsPerSegment`, applies spike-preserving min-max
 * bucket decimation so sharp historical peaks and troughs remain intact.
 */
export function decimateGapAware(
  series: AnnualObservation[],
  mode: MetricMode,
  smoothingWindow: number,
  maxPointsPerSegment = 240,
): DecimatedSeries {
  const segments: NumericPoint[][] = [];
  const bands: BandRange[] = [];
  let curRun: NumericPoint[] = [];
  let curBand: BandRange | null = null;

  const flushRun = () => {
    if (curRun.length > 0) {
      const smoothed =
        smoothingWindow > 1 ? smoothContiguousRun(curRun, smoothingWindow) : curRun;
      segments.push(minMaxBucketDecimate(smoothed, maxPointsPerSegment));
      curRun = [];
    }
  };

  const flushBand = () => {
    if (curBand) {
      bands.push(curBand);
      curBand = null;
    }
  };

  for (const obs of series) {
    const val = extractMetric(obs.status, mode);
    if (val !== null) {
      flushBand();
      const last = curRun.at(-1);
      if (last && obs.year !== last.year + 1) flushRun();
      curRun.push({ year: obs.year, value: val, obs });
    } else {
      flushRun();
      const kind =
        obs.status.status === "censored_below_threshold" ? "censored" : "unavailable";
      const reason =
        obs.status.status === "unavailable" ? obs.status.reason : undefined;
      const ub =
        obs.status.status === "censored_below_threshold"
          ? obs.status.upper_bound_ppm
          : undefined;
      if (curBand && curBand.kind === kind && curBand.endYear === obs.year - 1
          && curBand.upperBoundPpm === ub && curBand.reason === reason) {
        curBand.endYear = obs.year;
      } else {
        flushBand();
        curBand = {
          startYear: obs.year,
          endYear: obs.year,
          kind,
          upperBoundPpm: ub,
          reason,
        };
      }
    }
  }
  flushRun();
  flushBand();

  const changePoints = detectSimpleMeanShiftChangePoints(segments);
  return { segments, bands, changePoints };
}

/**
 * Centered moving average strictly inside one contiguous observed run (never across gaps).
 */
export function smoothContiguousRun(run: NumericPoint[], window: number): NumericPoint[] {
  const half = Math.floor(window / 2);
  return run.map((pt, idx) => {
    const lo = Math.max(0, idx - half);
    const hi = Math.min(run.length - 1, idx + half);
    let sum = 0;
    let cnt = 0;
    for (let i = lo; i <= hi; i++) {
      sum += run[i].value;
      cnt++;
    }
    return {
      year: pt.year,
      value: cnt > 0 ? sum / cnt : pt.value,
      obs: pt.obs,
    };
  });
}

/**
 * Spike-preserving min-max decimation: each bucket emits its earliest point, min point,
 * max point, and latest point in chronological order, guaranteeing spikes are never lost.
 */
export function minMaxBucketDecimate(
  pts: NumericPoint[],
  targetMax: number,
): NumericPoint[] {
  if (pts.length <= targetMax || targetMax < 8) {
    return pts;
  }
  const buckets = Math.max(2, Math.floor(targetMax / 4));
  const step = pts.length / buckets;
  const out: NumericPoint[] = [];
  let lastPushedIdx = -1;

  for (let b = 0; b < buckets; b++) {
    const start = Math.floor(b * step);
    const end = Math.min(pts.length, Math.floor((b + 1) * step));
    if (start >= end) continue;
    let minIdx = start;
    let maxIdx = start;
    for (let i = start + 1; i < end; i++) {
      if (pts[i].value < pts[minIdx].value) minIdx = i;
      if (pts[i].value > pts[maxIdx].value) maxIdx = i;
    }
    const indices = Array.from(new Set([start, minIdx, maxIdx, end - 1])).sort(
      (a, b2) => a - b2,
    );
    for (const idx of indices) {
      if (idx > lastPushedIdx) {
        out.push(pts[idx]);
        lastPushedIdx = idx;
      }
    }
  }
  return out;
}

/**
 * Lightweight BIC-style single-split variance reduction detector for UI change-point overlays.
 */
function detectSimpleMeanShiftChangePoints(segments: NumericPoint[][]): number[] {
  const flat = segments.flat();
  if (flat.length < 16) return [];
  const vals = flat.map((p) => Math.log1p(Math.max(0, p.value)));
  const n = vals.length;
  const totalMean = vals.reduce((a, b) => a + b, 0) / n;
  const totalSse = vals.reduce((acc, v) => acc + (v - totalMean) ** 2, 0);
  if (totalSse <= 1e-9) return [];

  let bestIdx = -1;
  let bestGain = 0;
  for (let k = 6; k <= n - 6; k++) {
    let sumL = 0;
    for (let i = 0; i < k; i++) sumL += vals[i];
    const mL = sumL / k;
    let sumR = 0;
    for (let i = k; i < n; i++) sumR += vals[i];
    const mR = sumR / (n - k);
    let sse = 0;
    for (let i = 0; i < k; i++) sse += (vals[i] - mL) ** 2;
    for (let i = k; i < n; i++) sse += (vals[i] - mR) ** 2;
    const gain = (totalSse - sse) / totalSse;
    if (gain > bestGain) {
      bestGain = gain;
      bestIdx = k;
    }
  }
  if (bestIdx > 0 && bestGain > 0.25) {
    return [flat[bestIdx].year];
  }
  return [];
}

/**
 * Generates a provenance-complete CSV export matching backend schema.
 */
export function buildProvenanceCsv(
  results: SeriesQueryResponse[],
  lexiconSha: string,
): string {
  const lines = [
    `# lexicon_sha256=${lexiconSha}`,
    "term,canonical,corpus,corpus_version,view,year,status,match_count,volume_count,ppm,doc_rate_ppm,upper_bound_corpus_total,unavailability_reason",
  ];
  for (const r of results) {
    for (const o of r.series) {
      const s = o.status;
      if (s.status === "observed") {
        lines.push(
          `${r.query},${r.canonical_term},${r.corpus},${r.corpus_version},${JSON.stringify(r.view)},${o.year},observed,${s.match_count},${s.volume_count},${s.ppm.toFixed(8)},${s.doc_rate_ppm?.toFixed(8) ?? ""},,`,
        );
      } else if (s.status === "censored_below_threshold") {
        lines.push(
          `${r.query},${r.canonical_term},${r.corpus},${r.corpus_version},${JSON.stringify(r.view)},${o.year},censored_below_threshold,,,,,${s.upper_bound_corpus_total},`,
        );
      } else if (s.status === "unavailable") {
        lines.push(
          `${r.query},${r.canonical_term},${r.corpus},${r.corpus_version},${JSON.stringify(r.view)},${o.year},unavailable,,,,,,${s.reason}`,
        );
      } else {
        lines.push(
          `${r.query},${r.canonical_term},${r.corpus},${r.corpus_version},${JSON.stringify(r.view)},${o.year},measurable_zero,0,0,0,0,,`,
        );
      }
    }
  }
  return lines.join("\n") + "\n";
}
