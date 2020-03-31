import { describe, expect, it } from "vitest";
import { computeTwoCorpusEventStudy } from "../did_client";
import { summarizePosDrift, type PosDistributionReport } from "../pos_drift_client";
import type { SeriesQueryResponse } from "../types";

function makeSeries(corpus: "eng-us-2020" | "eng-gb-2020", fn: (yr: number) => number): SeriesQueryResponse {
  return {
    query: "color",
    canonical_term: "color",
    in_lexicon: true,
    lexeme_id: 1,
    category: "common_word",
    corpus,
    corpus_version: "20200217",
    view: "case_folded_surface",
    partition_complete: true,
    series: Array.from({ length: 25 }, (_, i) => {
      const year = 1980 + i;
      return {
        year,
        corpus,
        view: "case_folded_surface",
        status: { status: "observed", match_count: 100, volume_count: 20, ppm: fn(year), doc_rate_ppm: null },
      };
    }),
    summary: {
      start_year: 1980,
      end_year: 2004,
      total_years: 25,
      observed_years: 25,
      censored_years: 0,
      unavailable_years: 0,
      measurable_zero_years: 0,
      total_match_count: 2500,
      total_volume_count: 500,
      peak_year: 2000,
      peak_ppm: 50,
      mean_observed_ppm: 25,
    },
    cost: { cache_hits: 0, cache_misses: 1, disk_bytes_read: 0, elapsed_micros: 5 },
  };
}

describe("POS drift and TWFE Event-Study helpers", () => {
  it("computes DiD post-shock jump while keeping parallel pre-trend flat", () => {
    const tr = makeSeries("eng-us-2020", (y) => (y >= 1992 ? 40 : 10));
    const ct = makeSeries("eng-gb-2020", () => 10);
    const out = computeTwoCorpusEventStudy(tr, ct, 1992, 6);
    expect(out).not.toBeNull();
    expect(out!.parallelPreCheck).toBe(true);
    expect(out!.didAtt).toBeGreaterThan(1.0);
  });

  it("summarizes nominalization drift across POS decade shares", () => {
    const rep: PosDistributionReport = {
      term: "impact",
      corpus: "eng-us-2020",
      start_year: 1960,
      end_year: 2010,
      dominant_pos: "NOUN",
      nominalization_shift: 0.14,
      mean_entropy_bits: 1.42,
      decades: [
        { decade: 1960, total_pos_ppm: 20, shares: { NOUN: 0.6, VERB: 0.4 }, shannon_entropy_bits: 0.97, noun_to_verb_ratio: 1.5 },
        { decade: 2010, total_pos_ppm: 45, shares: { NOUN: 0.74, VERB: 0.26 }, shannon_entropy_bits: 0.83, noun_to_verb_ratio: 2.85 },
      ],
    };
    const sum = summarizePosDrift(rep);
    expect(sum.decadeCount).toBe(2);
    expect(sum.nounDirectionLabel).toContain("Nominalizing");
  });
});
