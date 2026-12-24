import { describe, expect, it } from "vitest";
import { fitClientInterruptedTimeSeries } from "./its_calc";
import { buildLatexEraTable, buildReproducibleShellScript } from "./latex_export";
import type { AnnualObservation, SeriesQueryResponse } from "./types";

function makeObs(year: number, ppm: number): AnnualObservation {
  return {
    year,
    corpus: "eng-us-2020",
    view: "case_folded",
    status: { status: "observed", match_count: Math.round(ppm * 100), volume_count: 10, ppm, doc_rate_ppm: null },
  };
}

describe("client ITS event study and LaTeX exporter", () => {
  it("recovers planted level and slope step changes cleanly", () => {
    const series: AnnualObservation[] = [];
    for (let y = 1920; y < 2000; y += 1) {
      const tDec = (y - 1960) / 10;
      const post = y >= 1960 ? 1 : 0;
      const ppm = 5.0 + 0.4 * (tDec + 4) + 3.0 * post + 1.2 * (post ? tDec : 0);
      series.push(makeObs(y, ppm));
    }
    const fit = fitClientInterruptedTimeSeries(series, 1960);
    expect(fit).not.toBeNull();
    expect(fit!.levelJumpBeta2).toBeCloseTo(3.0, 2);
    expect(fit!.slopeChangeBeta3PerDecade).toBeCloseTo(1.2, 2);
    expect(fit!.cumulativeExcessPpm).toBeGreaterThan(100);
  });

  it("formats booktabs LaTeX table and shell script cleanly", () => {
    const resp: SeriesQueryResponse = {
      query: "colour",
      canonical_term: "colour",
      in_lexicon: true,
      lexeme_id: 1,
      category: "common_word",
      corpus: "eng-gb-2020",
      corpus_version: "20200217",
      view: "case_folded",
      partition_complete: true,
      series: [makeObs(1840, 20.0), makeObs(1985, 80.0)],
      summary: {
        start_year: 1840,
        end_year: 1985,
        total_years: 2,
        observed_years: 2,
        censored_years: 0,
        unavailable_years: 0,
        measurable_zero_years: 0,
        total_match_count: 10000,
        total_volume_count: 20,
        peak_year: 1985,
        peak_ppm: 80,
        mean_observed_ppm: 50,
      },
      cost: { cache_hits: 0, cache_misses: 1, disk_bytes_read: 0, elapsed_micros: 12 },
    };
    const ltx = buildLatexEraTable(resp, "sha256test");
    expect(ltx).toContain("Trough PPM (Year)");
    expect(ltx).toContain("\\toprule");
    expect(ltx).toContain("80.000 (1985)");
    const sh = buildReproducibleShellScript("colour", ["eng-us-2020", "eng-gb-2020"], "case_folded", 1800, 2019);
    expect(sh).toContain("wordstrata compare-corpora");
  });
});
