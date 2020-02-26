import { describe, expect, it } from "vitest";
import { runClientDampedHoltConformal } from "./forecast_client";
import { damerauSimilarity, generateClientOcrCandidates, scoreClientOcrRisk } from "./ocr_client";
import type { AnnualObservation } from "./types";

describe("client OCR lattice and Damped Holt conformal forecaster", () => {
  it("generates historical long-s and ligature OCR repair candidates", () => {
    const cands = generateClientOcrCandidates("beft", 1);
    expect(cands.some((c) => c.candidate === "best")).toBe(true);
    expect(scoreClientOcrRisk("best", 1810)).toBeGreaterThan(scoreClientOcrRisk("best", 1980));
    expect(damerauSimilarity("colour", "color")).toBeGreaterThan(0.75);
  });

  it("evaluates causal Damped Holt walk-forward intervals without leakage", () => {
    const series: AnnualObservation[] = Array.from({ length: 45 }, (_, i) => ({
      year: 1960 + i,
      corpus: "eng-us-2020",
      view: "case_folded",
      status: {
        status: "observed",
        match_count: 2000 + i * 50,
        volume_count: 100,
        ppm: 10 + i * 0.25 + Math.sin(i * 0.4) * 0.3,
        doc_rate_ppm: null,
      },
    }));
    const rep = runClientDampedHoltConformal(series, 0.88, 0.45, 0.15, 12);
    expect(rep).not.toBeNull();
    expect(rep!.evalYearsCount).toBe(12);
    expect(rep!.rmsePpm).toBeLessThan(1.5);
    expect(rep!.empiricalCoverage80).toBeGreaterThanOrEqual(0.5);
  });
});
