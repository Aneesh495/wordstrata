import { describe, expect, it } from "vitest";
import {
  computeRollingIqrEnvelope,
  computeSenTrend,
  estimateLag1Autocorr,
  summarizeByEra,
} from "./stats";
import type { AnnualObservation } from "./types";

function makeObs(year: number, ppm: number | null, kind: "observed" | "censored" | "unavailable"): AnnualObservation {
  if (kind === "observed" && ppm !== null) {
    return {
      year,
      corpus: "eng-us-2020",
      view: "case_folded",
      status: { status: "observed", match_count: Math.round(ppm * 100), volume_count: 20, ppm, doc_rate_ppm: null },
    };
  }
  if (kind === "censored") {
    return {
      year,
      corpus: "eng-us-2020",
      view: "case_folded",
      status: { status: "censored_below_threshold", upper_bound_corpus_total: 40, upper_bound_ppm: 0.4 },
    };
  }
  return {
    year,
    corpus: "eng-us-2020",
    view: "case_folded",
    status: { status: "unavailable", reason: "NotIndexed" },
  };
}

describe("client time-series diagnostics", () => {
  it("recovers exact linear Theil-Sen slope ignoring censored years", () => {
    const series: AnnualObservation[] = [];
    for (let y = 1900; y < 1930; y += 1) {
      if (y % 7 === 0) {
        series.push(makeObs(y, null, "censored"));
      } else {
        // +2.0 ppm per decade -> +0.2 ppm per year
        series.push(makeObs(y, 10 + 0.2 * (y - 1900), "observed"));
      }
    }
    const sen = computeSenTrend(series);
    expect(sen).not.toBeNull();
    expect(sen!.slopePpmPerDecade).toBeCloseTo(2.0, 3);
    expect(sen!.mannKendallTau).toBeGreaterThan(0.95);
    expect(sen!.nObserved).toBe(26);
  });

  it("segregates observed, censored, and unavailable years inside era buckets", () => {
    const series: AnnualObservation[] = [
      makeObs(1840, 4.0, "observed"),
      makeObs(1841, null, "censored"),
      makeObs(1842, null, "unavailable"),
      makeObs(1980, 12.0, "observed"),
      makeObs(1981, 16.0, "observed"),
    ];
    const buckets = summarizeByEra(series);
    expect(buckets[0].observedYears).toBe(1);
    expect(buckets[0].censoredYears).toBe(1);
    expect(buckets[0].unavailableYears).toBe(1);
    expect(buckets[0].meanPpm).toBeCloseTo(4.0, 5);
    expect(buckets[3].meanPpm).toBeCloseTo(14.0, 5);
  });

  it("builds ordered IQR quantiles and measures autocorrelation", () => {
    const series: AnnualObservation[] = [];
    for (let y = 1950; y <= 1980; y += 1) {
      series.push(makeObs(y, 5.0 + (y - 1950) * 0.4, "observed"));
    }
    const env = computeRollingIqrEnvelope(series, 3);
    expect(env.length).toBe(31);
    expect(env[10].q25).toBeLessThanOrEqual(env[10].median);
    expect(env[10].median).toBeLessThanOrEqual(env[10].q75);
    const rho = estimateLag1Autocorr(series);
    expect(rho).not.toBeNull();
    expect(rho!).toBeGreaterThan(0.95);
  });
});
