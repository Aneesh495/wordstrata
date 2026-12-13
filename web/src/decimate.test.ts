import { describe, expect, it } from "vitest";
import { buildProvenanceCsv, decimateGapAware, minMaxBucketDecimate } from "./decimate";
import { validateDslSyntax } from "./dsl";
import type { AnnualObservation, SeriesQueryResponse } from "./types";

describe("decimateGapAware", () => {
  it("never bridges across censored or unavailable gaps", () => {
    const series: AnnualObservation[] = [
      { year: 1900, corpus: "eng-us-2020", view: "case_folded", status: { status: "observed", match_count: 10, volume_count: 5, ppm: 1.0, doc_rate_ppm: 2.0 } },
      { year: 1901, corpus: "eng-us-2020", view: "case_folded", status: { status: "censored_below_threshold", upper_bound_corpus_total: 40, upper_bound_ppm: 0.1 } },
      { year: 1902, corpus: "eng-us-2020", view: "case_folded", status: { status: "unavailable", reason: "YearZeroDenominator" } },
      { year: 1903, corpus: "eng-us-2020", view: "case_folded", status: { status: "observed", match_count: 20, volume_count: 8, ppm: 2.0, doc_rate_ppm: 3.0 } },
    ];
    const dec = decimateGapAware(series, "ppm", 1);
    expect(dec.segments.length).toBe(2);
    expect(dec.segments[0][0].year).toBe(1900);
    expect(dec.segments[1][0].year).toBe(1903);
    expect(dec.bands.length).toBe(2);
    expect(dec.bands[0].kind).toBe("censored");
    expect(dec.bands[1].kind).toBe("unavailable");
  });

  it("preserves sharp spikes under min-max bucket decimation", () => {
    const pts = Array.from({ length: 200 }, (_, i) => ({
      year: 1800 + i,
      value: i === 118 ? 999.0 : 1.0,
      obs: {
        year: 1800 + i,
        corpus: "eng-2020" as const,
        view: "case_folded",
        status: { status: "observed" as const, match_count: 1, volume_count: 1, ppm: i === 118 ? 999.0 : 1.0, doc_rate_ppm: 1.0 },
      },
    }));
    const dec = minMaxBucketDecimate(pts, 40);
    expect(dec.length).toBeLessThanOrEqual(48);
    expect(dec.some((p) => p.year === 1918 && p.value === 999.0)).toBe(true);
  });

  it("exports exact provenance header and status rows", () => {
    const resp: SeriesQueryResponse = {
      query: "colour",
      canonical_term: "colour",
      in_lexicon: true,
      lexeme_id: 1,
      category: "spelling_variant",
      corpus: "eng-gb-2020",
      corpus_version: "googlebooks-eng-gb-20200217",
      view: "case_folded",
      partition_complete: true,
      series: [
        { year: 1900, corpus: "eng-gb-2020", view: "case_folded", status: { status: "observed", match_count: 50, volume_count: 10, ppm: 5.0, doc_rate_ppm: 10.0 } },
      ],
      summary: {
        start_year: 1900,
        end_year: 1900,
        total_years: 1,
        observed_years: 1,
        censored_years: 0,
        unavailable_years: 0,
        measurable_zero_years: 0,
        total_match_count: 50,
        total_volume_count: 10,
        peak_year: 1900,
        peak_ppm: 5.0,
        mean_observed_ppm: 5.0,
      },
      cost: { cache_hits: 0, cache_misses: 1, disk_bytes_read: 100, elapsed_micros: 50 },
    };
    const csv = buildProvenanceCsv([resp], "abc123");
    expect(csv).toContain("# lexicon_sha256=abc123");
    expect(csv).toContain("colour,colour,eng-gb-2020");
  });

  it("validates Ngram composition DSL parentheses and brackets", () => {
    expect(validateDslSyntax("(color + colour)").valid).toBe(true);
    expect(validateDslSyntax("([nursery school] / kindergarten)").valid).toBe(true);
    expect(validateDslSyntax("(color + colour").valid).toBe(false);
    expect(validateDslSyntax("[unclosed").valid).toBe(false);
  });
});

const observation = (year: number, status: AnnualObservation['status']): AnnualObservation => ({ year, corpus: 'eng-us-2020', view: 'case_folded', status });
const observed = (year: number, ppm: number) => observation(year, {
  status: 'observed', ppm, match_count: 1, volume_count: 1, doc_rate_ppm: null,
});
const censored = (year: number, bound: number) => observation(year, {
  status: 'censored_below_threshold', upper_bound_corpus_total: 40, upper_bound_ppm: bound,
});

it('an omitted year splits chart lines and smoothing windows', () => {
  const result = decimateGapAware([observed(1900, 1), observed(1902, 9), observed(1903, 11)], 'ppm', 3);
  expect(result.segments.map(run => run.map(point => [point.year, point.value])))
    .toEqual([[[1900, 1]], [[1902, 10], [1903, 10]]]);
  expect(result.bands).toEqual([]);
});

it('adjacent censoring years keep their respective bounds', () => {
  const result = decimateGapAware([censored(1900, 0.1), censored(1901, 0.2), censored(1902, 0.2)], 'ppm', 1);
  expect(result.bands.map(band => [band.startYear, band.endYear, band.upperBoundPpm])).toEqual(
    [[1900, 1900, 0.1], [1901, 1902, 0.2]]);
});

it('adjacent unavailability reasons are not relabeled', () => {
  const result = decimateGapAware([
    observation(1900, { status: 'unavailable', reason: 'YearZeroDenominator' }),
    observation(1901, { status: 'unavailable', reason: 'PartialPartition' }),
  ], 'ppm', 1);
  expect(result.bands.map(band => [band.startYear, band.endYear, band.reason])).toEqual(
    [[1900, 1900, 'YearZeroDenominator'], [1901, 1901, 'PartialPartition']]);
});
