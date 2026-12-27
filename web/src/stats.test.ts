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

it("retains observed extrema despite era averaging and honors measured zeros", () => {
  const entry = (year: number, status: AnnualObservation["status"]): AnnualObservation => ({
    year, corpus: "eng-2020", view: "case_folded", status,
  });
  const obs = (year: number, ppm: number) => entry(year, {
    status:"observed", ppm, match_count: 1, volume_count: 1, doc_rate_ppm: 1,
  });
  const zero = entry(1901, {status:"measurable_zero",total_tokens:100,total_docs:10});
  const censored = entry(1902, {status:"censored_below_threshold",upper_bound_corpus_total:40,upper_bound_ppm:0.01});
  const rows = [obs(1904,100), obs(1900,100), zero, censored, obs(1903,1)];
  const bucket = summarizeByEra(rows, [{label:"control",start:1900,end:1904}])[0];
  expect(bucket).toMatchObject({peakPpm:100,peakYear:1900,troughPpm:0,troughYear:1901,observedYears:4,censoredYears:1});
  const onlyZero = summarizeByEra([zero], [{label:"zero",start:1901,end:1901}])[0];
  expect(onlyZero).toMatchObject({peakPpm:0,peakYear:1901,troughPpm:0,troughYear:1901});
  const unknown = summarizeByEra([censored], [{label:"unknown",start:1902,end:1902}])[0];
  expect(unknown).toMatchObject({peakPpm:null,peakYear:null,troughPpm:null,troughYear:null});
});


it("adjusts the mathematical Mann-Kendall variance for tied observations", () => {
  const series = [1,1,2,2].map((v,i) => makeObs(1900+i,v,"observed"));
  const result = computeSenTrend(series)!;
  // Four increasing pairs; two size-two tie groups.
  const variance = (4*3*13 - 2*2*1*9)/18;
  expect(result.zScore).toBeCloseTo(3/Math.sqrt(variance),3);
  expect(computeSenTrend([3,3,3,3].map((v,i)=>makeObs(1900+i,v,"observed")))!.zScore).toBe(0);
  expect(computeSenTrend([2,2,1,1].map((v,i)=>makeObs(1900+i,v,"observed")))!.zScore).toBeCloseTo(-3/Math.sqrt(variance),3);
});

it("anchors the separate-median Sen intercept at the first year for even samples", () => {
  for (const years of [[1900,1901,1902,1903],[1900,1902,1908,1920]]) {
    const series = years.map(y => makeObs(y,10+2*(y-1900),"observed")).reverse();
    expect(computeSenTrend(series)).toMatchObject({slopePpmPerDecade:20,interceptAtStart:10});
  }
  const falling = [1900,1901,1903,1908].map(y=>makeObs(y,30-2*(y-1900),"observed"));
  expect(computeSenTrend(falling)).toMatchObject({slopePpmPerDecade:-20,interceptAtStart:30});
});


it("lag-one correlation is invariant under represented offsets and scales", () => {
  for (const scale of [1, 1e-200, 1e-8, 1e150]) {
    expect(estimateLag1Autocorr([0,1,2,3,4,5].map((v,i) => makeObs(1900+i,v*scale,"observed")))).toBe(1);
    expect(estimateLag1Autocorr([0,1,0,1,0,1].map((v,i) => makeObs(1900+i,v*scale,"observed")))).toBe(-1);
    expect(estimateLag1Autocorr([1,1,1,1,1,1].map((v,i) => makeObs(1900+i,v*scale,"observed")))).toBe(0);
  }
  expect(estimateLag1Autocorr([0,2,4,6,8,10].map((v,i) => makeObs(1900+i,1e16+v,"observed")))).toBe(1);
  expect(estimateLag1Autocorr([0,1,2,3,4,5].map((v,i) => makeObs(1900+2*i,v,"observed")))).toBeNull();
});


it("rejects ambiguous duplicate observed years for distinct-time diagnostics", () => {
  const series = [0,1,2,3,4,5,6].map((v,i) => makeObs(1900+i,v,"observed"));
  const ambiguous = [...series, makeObs(1902,100,"observed")];
  expect(computeSenTrend(ambiguous)).toBeNull();
  expect(estimateLag1Autocorr(ambiguous)).toBeNull();
  expect(computeSenTrend([...series, makeObs(1902,null,"censored")])?.slopePpmPerDecade).toBe(10);
  expect(estimateLag1Autocorr(series)).toBe(1);
});
