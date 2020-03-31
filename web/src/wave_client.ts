export type DiffusionArchetype =
  | "emergent_neologism"
  | "sustained_growth"
  | "oscillating_fad"
  | "secular_decline"
  | "dormant_revival"
  | "plateaued_core"
  | "insufficient_signal";

export interface LexicalWaveReport {
  term: string;
  corpus: string;
  archetype: DiffusionArchetype;
  observed_years: number;
  onset_year: number | null;
  peak_year: number | null;
  peak_ppm: number | null;
  takeoff_cagr_pct: number | null;
  post_peak_cagr_pct: number | null;
  half_life_after_peak_years: number | null;
  burstiness_cv: number;
  local_peaks_count: number;
}

const AMBIGUOUS_CAP_TERMS = new Set([
  "may",
  "march",
  "august",
  "polish",
  "turkey",
  "china",
  "us",
  "aids",
  "apple",
  "bush",
  "grant",
  "brown",
  "bill",
  "grace",
  "mark",
  "job",
  "nice",
  "reading",
  "mobile",
]);

export function checkCapitonymCollisionRisk(term: string): {
  highRisk: boolean;
  note: string;
} {
  const norm = term.trim().toLowerCase();
  if (AMBIGUOUS_CAP_TERMS.has(norm)) {
    return {
      highRisk: true,
      note: `"${term}" carries mixed Proper/Acronym capitalization senses; compare Strict Surface vs Case Folded.`,
    };
  }
  return { highRisk: false, note: "Low capitalization homograph ambiguity." };
}

export function formatArchetypeLabel(a: DiffusionArchetype): string {
  switch (a) {
    case "emergent_neologism":
      return "Emergent Neologism";
    case "sustained_growth":
      return "Sustained Growth";
    case "oscillating_fad":
      return "Oscillating Fad";
    case "secular_decline":
      return "Secular Decline";
    case "dormant_revival":
      return "Dormant Revival";
    case "plateaued_core":
      return "Plateaued Core";
    default:
      return "Insufficient Signal";
  }
}

export async function fetchLexicalWave(
  term: string,
  corpus: string,
  startYear: number,
  endYear: number,
): Promise<LexicalWaveReport> {
  const params = new URLSearchParams({
    term,
    corpus,
    start: String(startYear),
    end: String(endYear),
  });
  const resp = await fetch(`/api/v1/lexical-wave?${params.toString()}`);
  if (!resp.ok) throw new Error(`HTTP ${resp.status} fetching lexical wave`);
  return resp.json();
}
