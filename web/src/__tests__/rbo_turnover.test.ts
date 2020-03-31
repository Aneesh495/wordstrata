import { describe, expect, it } from "vitest";
import { computeZipfRbo } from "../rbo_client";
import { computeTemporalConcentration } from "../register_calc";
import type { SeriesQueryResponse, ZipfRankEntry } from "../types";

const mk = (words: string[]): ZipfRankEntry[] =>
  words.map((canonical, idx) => ({
    rank: idx + 1,
    lexeme_id: idx + 1,
    canonical,
    category: "common_word",
    total_match_count: 1000 - idx * 50,
    total_volume_count: 100 - idx * 5,
  }));

describe("RBO vocabulary overlap", () => {
  it("computes high RBO for nearly aligned corpora and exposes exclusive terms", () => {
    const a = mk(["the", "and", "computer", "color", "science"]);
    const b = mk(["the", "and", "computer", "colour", "art"]);
    const rep = computeZipfRbo(a, b, 0.85);
    expect(rep.rboScore).toBeGreaterThan(0.7);
    expect(rep.exclusiveA).toContain("color");
    expect(rep.exclusiveB).toContain("colour");
  });

  it("distinguishes uniform series from concentrated spikes via Gini", () => {
    const mkSeries = (vals: number[]): SeriesQueryResponse => ({
      query: "x",
      canonical_term: "x",
      in_lexicon: true,
      lexeme_id: 1,
      category: "common_word",
      corpus: "eng-us-2020",
      corpus_version: "20200217",
      view: "case_folded_surface",
      partition_complete: true,
      series: vals.map((ppm, i) => ({
        year: 1990 + i,
        corpus: "eng-us-2020",
        view: "case_folded_surface",
        status: { status: "observed", match_count: 100, volume_count: 10, ppm, doc_rate_ppm: null },
      })),
      summary: {
        start_year: 1990,
        end_year: 1990 + vals.length - 1,
        total_years: vals.length,
        observed_years: vals.length,
        censored_years: 0,
        unavailable_years: 0,
        measurable_zero_years: 0,
        total_match_count: 1000,
        total_volume_count: 100,
        peak_year: 1990,
        peak_ppm: 10,
        mean_observed_ppm: 10,
      },
      cost: { cache_hits: 0, cache_misses: 1, disk_bytes_read: 0, elapsed_micros: 1 },
    });
    const flat = computeTemporalConcentration(mkSeries([10, 10, 10, 10, 10]));
    const spike = computeTemporalConcentration(mkSeries([0.1, 0.1, 0.1, 0.1, 50]));
    expect(flat.giniConcentration).toBeLessThan(0.05);
    expect(spike.giniConcentration).toBeGreaterThan(0.6);
  });
});
