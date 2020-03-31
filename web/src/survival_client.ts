import type { SeriesQueryResponse } from "./types";

export interface KmStepPoint {
  duration: number;
  atRisk: number;
  events: number;
  censored: number;
  survival: number;
  ciLow: number;
  ciHigh: number;
}

export interface CorpusPersistenceProfile {
  corpus: string;
  firstObservedYear: number | null;
  lastObservedYear: number | null;
  censoredExitYears: number;
  activeSpanYears: number;
  fadeEventOccurred: boolean;
}

export function extractPersistenceProfiles(
  results: SeriesQueryResponse[],
  thresholdPpm = 0.05,
): CorpusPersistenceProfile[] {
  return results.map((res) => {
    const obsYrs = res.series
      .filter((r) => r.status.status === "observed" && r.status.ppm >= thresholdPpm)
      .map((r) => r.year);
    const maxSpanYr = res.series.reduce((m, r) => Math.max(m, r.year), 0);
    const censoredExitYears = res.series.filter(
      (r) => r.status.status === "censored_below_threshold",
    ).length;
    if (obsYrs.length === 0) {
      return {
        corpus: res.corpus,
        firstObservedYear: null,
        lastObservedYear: null,
        censoredExitYears,
        activeSpanYears: 0,
        fadeEventOccurred: false,
      };
    }
    const first = Math.min(...obsYrs);
    const last = Math.max(...obsYrs);
    return {
      corpus: res.corpus,
      firstObservedYear: first,
      lastObservedYear: last,
      censoredExitYears,
      activeSpanYears: Math.max(1, last - first + 1),
      fadeEventOccurred: last < maxSpanYr - 4,
    };
  });
}

export function computeKaplanMeier(
  durations: number[],
  events: boolean[],
): KmStepPoint[] {
  if (durations.length === 0 || durations.length !== events.length) return [];
  const times = Array.from(new Set(durations.map((d) => Math.max(1, Math.round(d))))).sort(
    (a, b) => a - b,
  );
  let atRisk = durations.length;
  let surv = 1;
  let greenwood = 0;
  const out: KmStepPoint[] = [];

  for (const t of times) {
    let ev = 0;
    let ce = 0;
    for (let i = 0; i < durations.length; i++) {
      if (Math.max(1, Math.round(durations[i])) === t) {
        if (events[i]) ev += 1;
        else ce += 1;
      }
    }
    if (ev > 0 && atRisk > 0) {
      surv *= 1 - ev / atRisk;
      if (atRisk > ev) greenwood += ev / (atRisk * (atRisk - ev));
    }
    const se = surv * Math.sqrt(Math.max(0, greenwood));
    out.push({
      duration: t,
      atRisk,
      events: ev,
      censored: ce,
      survival: Number(surv.toFixed(4)),
      ciLow: Number(Math.max(0, surv - 1.96 * se).toFixed(4)),
      ciHigh: Number(Math.min(1, surv + 1.96 * se).toFixed(4)),
    });
    atRisk -= ev + ce;
  }
  return out;
}
