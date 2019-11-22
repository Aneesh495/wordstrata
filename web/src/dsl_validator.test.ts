import { describe, expect, it } from "vitest";
import {
  buildBibtexCitation,
  computeRatioBetweenSeries,
  summarizeStatusVector,
  validateDslExpression,
} from "./dsl_validator";
import type { SeriesQueryResponse } from "./types";

function dummyResponse(corpus: "eng-us-2020" | "eng-gb-2020", obs: Array<[number, number | "censored"]>): SeriesQueryResponse {
  return {
    query: "colour",
    canonical_term: "colour",
    in_lexicon: true,
    lexeme_id: 1,
    category: "common_word",
    corpus,
    corpus_version: "20200217",
    view: "case_folded",
    partition_complete: true,
    series: obs.map(([year, val]) => ({
      year,
      corpus,
      view: "case_folded",
      status:
        val === "censored"
          ? { status: "censored_below_threshold", upper_bound_corpus_total: 40, upper_bound_ppm: 0.1 }
          : { status: "observed", match_count: 100, volume_count: 10, ppm: val, doc_rate_ppm: null },
    })),
    summary: {
      start_year: 1900,
      end_year: 1902,
      total_years: 3,
      observed_years: 2,
      censored_years: 1,
      unavailable_years: 0,
      measurable_zero_years: 0,
      total_match_count: 200,
      total_volume_count: 20,
      peak_year: 1900,
      peak_ppm: 10,
      mean_observed_ppm: 10,
    },
    cost: { cache_hits: 0, cache_misses: 1, disk_bytes_read: 0, elapsed_micros: 40 },
  };
}

describe("DSL validator and provenance helpers", () => {
  it("flags unbalanced parentheses, corpus overlap, and censored division warnings", () => {
    const okPlan = validateDslExpression('term("colour", corpus="eng-gb-2020") / term("color", corpus="eng-2020")');
    expect(okPlan.referencedTerms).toEqual(["colour", "color"]);
    expect(okPlan.hasDivisionByPossiblyCensoredDenominator).toBe(true);
    expect(okPlan.issues.some((i) => i.code === "CENSORED_DENOMINATOR_PROPAGATION")).toBe(true);

    const badPlan = validateDslExpression('term("colour") + (term("color")');
    expect(badPlan.issues.some((i) => i.code === "UNBALANCED_PARENS" && i.severity === "error")).toBe(true);
  });

  it("propagates censoring across series ratio division without fabricating zero", () => {
    const a = dummyResponse("eng-gb-2020", [
      [1900, 20.0],
      [1901, 25.0],
    ]);
    const b = dummyResponse("eng-us-2020", [
      [1900, 10.0],
      [1901, "censored"],
    ]);
    const ratios = computeRatioBetweenSeries(a, b);
    expect(ratios[0].ratio).toBeCloseTo(2.0, 5);
    expect(ratios[1].ratio).toBeNull();
    expect(ratios[1].state).toBe("censored");
    const vec = summarizeStatusVector(b.series);
    expect(vec.observed).toBe(1);
    expect(vec.censored).toBe(1);
    expect(buildBibtexCitation("colour", "eng-gb-2020", "abcdef1234567890")).toContain("@misc");
  });
});
