export interface DecadePosBreakdown {
  decade: number;
  total_pos_ppm: number;
  shares: Record<string, number>;
  shannon_entropy_bits: number;
  noun_to_verb_ratio: number | null;
}

export interface PosDistributionReport {
  term: string;
  corpus: string;
  start_year: number;
  end_year: number;
  dominant_pos: string | null;
  nominalization_shift: number | null;
  mean_entropy_bits: number;
  decades: DecadePosBreakdown[];
}

export const POS_TAG_COLORS: Record<string, string> = {
  NOUN: "#2563eb",
  VERB: "#dc2626",
  ADJ: "#059669",
  ADV: "#d97706",
  PROPN: "#7c3aed",
};

export function summarizePosDrift(report: PosDistributionReport | null): {
  decadeCount: number;
  maxEntropyDecade: number | null;
  nounDirectionLabel: string;
} {
  if (!report || report.decades.length === 0) {
    return { decadeCount: 0, maxEntropyDecade: null, nounDirectionLabel: "No POS rows observed" };
  }
  const maxEnt = report.decades.reduce((best, cur) =>
    cur.shannon_entropy_bits > best.shannon_entropy_bits ? cur : best,
  );
  const shift = report.nominalization_shift ?? 0;
  let nounDirectionLabel = "Stable POS balance";
  if (shift >= 0.05) nounDirectionLabel = `Nominalizing (+${(shift * 100).toFixed(1)}pp NOUN)`;
  else if (shift <= -0.05) nounDirectionLabel = `Verbalizing (${(shift * 100).toFixed(1)}pp NOUN)`;
  return {
    decadeCount: report.decades.length,
    maxEntropyDecade: maxEnt.decade,
    nounDirectionLabel,
  };
}

export async function fetchPosDrift(
  term: string,
  corpus: string,
  startYear: number,
  endYear: number,
): Promise<PosDistributionReport> {
  const params = new URLSearchParams({
    term,
    corpus,
    start: String(startYear),
    end: String(endYear),
  });
  const resp = await fetch(`/api/v1/pos-drift?${params.toString()}`);
  if (!resp.ok) throw new Error(`HTTP ${resp.status} fetching POS drift`);
  return resp.json();
}
