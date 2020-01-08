import { describe, expect, it } from "vitest";
import {
  computeStationaryLeadLagCcf,
  detectClientChangepoints,
  fitZipfPowerLaw,
} from "./analytics";
import type { AnnualObservation, ZipfRankEntry } from "./types";

function makeObs(year: number, ppm: number): AnnualObservation {
  return {
    year,
    corpus: "eng-us-2020",
    view: "case_folded",
    status: { status: "observed", match_count: Math.round(ppm * 100), volume_count: 10, ppm, doc_rate_ppm: null },
  };
}

describe("client structural breaks, lead-lag CCF, and Zipf fitter", () => {
  it("recovers structural change-point year and significant delta-BIC", () => {
    const series: AnnualObservation[] = [];
    for (let y = 1920; y < 1990; y += 1) {
      const ppm = y < 1955 ? 2.0 + 0.02 * (y - 1920) : 14.0 + 0.35 * (y - 1955);
      series.push(makeObs(y, ppm));
    }
    const res = detectClientChangepoints(series);
    expect(res.isSignificant).toBe(true);
    expect(res.breakYear).not.toBeNull();
    expect(Math.abs(res.breakYear! - 1955)).toBeLessThanOrEqual(2);
    expect(res.deltaBic).toBeGreaterThan(20);
    expect(res.cusumPath.length).toBe(70);
  });

  it("identifies positive lead lag when series A precedes series B by 2 years", () => {
    const sA: AnnualObservation[] = [];
    const sB: AnnualObservation[] = [];
    for (let y = 1900; y < 1980; y += 1) {
      const sig = Math.sin((y - 1900) * 0.45) * 4.0 + 12.0;
      const lagSig = Math.sin((y - 1902) * 0.45) * 4.0 + 12.0;
      sA.push(makeObs(y, sig));
      sB.push(makeObs(y, lagSig));
    }
    const ccf = computeStationaryLeadLagCcf(sA, sB, 5);
    const best = ccf.reduce((a, b) => (Math.abs(b.corrR) > Math.abs(a.corrR) ? b : a));
    expect(best.lagYears).toBe(2);
    expect(best.corrR).toBeGreaterThan(0.95);
  });

  it("recovers synthetic Zipf power-law exponent alpha", () => {
    const rows: ZipfRankEntry[] = Array.from({ length: 40 }, (_, i) => ({
      rank: i + 1,
      lexeme_id: i,
      canonical: `w${i}`,
      category: "common_word",
      total_match_count: Math.round(1_000_000 / Math.pow(i + 1, 1.15)),
      total_volume_count: 1000,
    }));
    const fit = fitZipfPowerLaw(rows);
    expect(fit).not.toBeNull();
    expect(fit!.exponentAlpha).toBeCloseTo(1.15, 2);
    expect(fit!.rSquared).toBeGreaterThan(0.99);
  });
});
