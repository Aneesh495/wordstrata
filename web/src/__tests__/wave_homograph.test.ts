import { describe, expect, it } from "vitest";
import { checkCapitonymCollisionRisk, formatArchetypeLabel } from "../wave_client";

describe("lexical wave and capitonym helpers", () => {
  it("flags known capitalization-collision capitonyms", () => {
    const risky = checkCapitonymCollisionRisk("Apple");
    expect(risky.highRisk).toBe(true);
    const clean = checkCapitonymCollisionRisk("algorithm");
    expect(clean.highRisk).toBe(false);
  });

  it("formats diffusion archetype identifiers", () => {
    expect(formatArchetypeLabel("emergent_neologism")).toBe("Emergent Neologism");
    expect(formatArchetypeLabel("dormant_revival")).toBe("Dormant Revival");
  });
});
