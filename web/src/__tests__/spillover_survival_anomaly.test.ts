import { describe, expect, it } from "vitest";
import { detectHampelAnomalies } from "../anomaly_client";
import { computeGrangerPair } from "../spillover_calc";
import { computeKaplanMeier } from "../survival_client";
import type { SeriesQueryResponse } from "../types";

describe("spillover, survival, and Hampel anomaly logic", () => {
  it("detects Granger lead-lag edge from shifted driving process", () => {
    const src: number[] = [0, 1];
    const tgt: number[] = [0, 0.2];
    for (let t = 2; t < 40; t++) {
      const sNext = src[t - 1] + Math.sin(t * 0.45) * 1.5;
      src.push(sNext);
      tgt.push(tgt[t - 1] + 0.75 * (src[t - 1] - src[t - 2]));
    }
    const edge = computeGrangerPair(src, tgt, "eng-us-2020", "eng-gb-2020");
    expect(edge).not.toBeNull();
    expect(edge!.fStat).toBeGreaterThan(5);
    expect(edge!.significant).toBe(true);
  });

  it("computes right-censored Kaplan-Meier survival step probabilities", () => {
    const km = computeKaplanMeier([5, 10, 15, 20], [true, false, true, false]);
    expect(km.length).toBe(4);
    expect(km[0].survival).toBe(0.75);
    expect(km[1].survival).toBe(0.75);
    expect(km[2].survival).toBe(0.375);
  });

  it("flags transient high-match/low-volume Hampel outliers", () => {
    const baseSeries = Array.from({ length: 15 }, (_, idx) => {
      const isSpike = idx === 7;
      return {
        year: 1990 + idx,
        corpus: "eng-gb-2020" as const,
        view: "case_folded_surface",
        status: {
          status: "observed" as const,
          match_count: isSpike ? 600 : 12,
          volume_count: isSpike ? 10 : 10,
          ppm: isSpike ? 45.0 : 1.0 + (idx % 2) * 0.1,
          doc_rate_ppm: null,
        },
      };
    });
    const fakeRes = {
      query: "beft",
      canonical_term: "beft",
      in_lexicon: false,
      lexeme_id: null,
      category: "archaic_form",
      corpus: "eng-gb-2020",
      corpus_version: "20200217",
      view: "case_folded_surface",
      partition_complete: true,
      series: baseSeries,
      summary: {
        start_year: 1990,
        end_year: 2004,
        total_years: 15,
        observed_years: 15,
        censored_years: 0,
        unavailable_years: 0,
        measurable_zero_years: 0,
        total_match_count: 700,
        total_volume_count: 150,
        first_observed_year: 1990,
        last_observed_year: 2004,
        peak_year: 1997,
        peak_ppm: 45,
        mean_observed_ppm: 3.9,
      },
      cost: { cache_hits: 0, cache_misses: 1, disk_bytes_read: 0, elapsed_micros: 10 },
    } as SeriesQueryResponse;

    const hits = detectHampelAnomalies([fakeRes], 4, 3.5, 5);
    expect(hits.length).toBeGreaterThanOrEqual(1);
    expect(hits[0].year).toBe(1997);
    expect(hits[0].artifactWarning).toBe(true);
  });
});
