import { describe, expect, it } from "vitest";
import { computeRandomEffectsPool } from "./meta_calc";

describe("DerSimonian-Laird random-effects pooler", () => {
  it("detects positive heterogeneity and widens pooled SE under heterogeneous strata", () => {
    const res = computeRandomEffectsPool([
      { label: "eng-us", estimate: 0.25, standardError: 0.04 },
      { label: "eng-gb", estimate: 0.65, standardError: 0.05 },
      { label: "eng-fiction", estimate: 0.42, standardError: 0.06 },
    ]);
    expect(res).not.toBeNull();
    expect(res!.iSquaredPct).toBeGreaterThan(80);
    expect(res!.tau2).toBeGreaterThan(0.01);
    expect(res!.ciLow).toBeLessThan(res!.pooledEstimate);
    expect(res!.ciHigh).toBeGreaterThan(res!.pooledEstimate);
  });
});
