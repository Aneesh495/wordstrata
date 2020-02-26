export interface OcrRuleSpec {
  observedSeq: string;
  intendedSeq: string;
  cost: number;
  eraPeakEndYear: number;
  note: string;
}

export interface ClientOcrCandidate {
  candidate: string;
  rulesApplied: string[];
  cost: number;
  likelihoodWeight: number;
}

const CONFUSABLE_RULES: OcrRuleSpec[] = [
  { observedSeq: "f", intendedSeq: "s", cost: 0.35, eraPeakEndYear: 1835, note: "medial long-s read as f" },
  { observedSeq: "s", intendedSeq: "f", cost: 0.45, eraPeakEndYear: 1835, note: "f misprinted or corrected to s" },
  { observedSeq: "ſ", intendedSeq: "s", cost: 0.05, eraPeakEndYear: 1835, note: "unicode long-s glyph" },
  { observedSeq: "rn", intendedSeq: "m", cost: 0.45, eraPeakEndYear: 1920, note: "rn ligature collapsed to m" },
  { observedSeq: "m", intendedSeq: "rn", cost: 0.55, eraPeakEndYear: 1920, note: "m split optically into rn" },
  { observedSeq: "cl", intendedSeq: "d", cost: 0.5, eraPeakEndYear: 1910, note: "broken c+l confused with d" },
  { observedSeq: "vv", intendedSeq: "w", cost: 0.3, eraPeakEndYear: 1750, note: "double-v digraph" },
  { observedSeq: "c", intendedSeq: "e", cost: 0.65, eraPeakEndYear: 1900, note: "crossbar loss turns e into c" },
  { observedSeq: "e", intendedSeq: "c", cost: 0.7, eraPeakEndYear: 1900, note: "inkbleed turns c into e" },
  { observedSeq: "1", intendedSeq: "l", cost: 0.4, eraPeakEndYear: 1980, note: "digit 1 read for lowercase l" },
  { observedSeq: "0", intendedSeq: "o", cost: 0.4, eraPeakEndYear: 1980, note: "digit 0 read for lowercase o" },
];

export function generateClientOcrCandidates(surface: string, maxEdits = 1): ClientOcrCandidate[] {
  const lower = surface.trim().toLowerCase();
  if (!lower) return [];
  const seen = new Set<string>([lower]);
  const results: ClientOcrCandidate[] = [];
  let frontier: Array<{ cur: string; rules: string[]; cost: number }> = [
    { cur: lower, rules: [], cost: 0 },
  ];

  for (let step = 0; step < Math.min(maxEdits, 2); step += 1) {
    const nextFrontier: Array<{ cur: string; rules: string[]; cost: number }> = [];
    for (const node of frontier) {
      for (const rule of CONFUSABLE_RULES) {
        let searchIdx = 0;
        while (searchIdx <= node.cur.length) {
          const hit = node.cur.indexOf(rule.observedSeq, searchIdx);
          if (hit < 0) break;
          if (rule.observedSeq === "f" && hit + 1 === node.cur.length) {
            searchIdx = hit + 1;
            continue;
          }
          const cand =
            node.cur.slice(0, hit) +
            rule.intendedSeq +
            node.cur.slice(hit + rule.observedSeq.length);
          const cost = node.cost + rule.cost;
          const rulesApplied = [...node.rules, `${rule.observedSeq}->${rule.intendedSeq}`];
          if (!seen.has(cand)) {
            seen.add(cand);
            results.push({
              candidate: cand,
              rulesApplied,
              cost: Number(cost.toFixed(3)),
              likelihoodWeight: Number(Math.exp(-cost * 2.2).toFixed(4)),
            });
            nextFrontier.push({ cur: cand, rules: rulesApplied, cost });
          }
          searchIdx = hit + Math.max(rule.observedSeq.length, 1);
        }
      }
    }
    frontier = nextFrontier;
  }

  results.sort((a, b) => a.cost - b.cost || a.candidate.localeCompare(b.candidate));
  return results.slice(0, 14);
}

export function scoreClientOcrRisk(term: string, referenceYear = 1815): number {
  const lower = term.trim().toLowerCase();
  if (!lower) return 0;
  let hazard = 0;
  for (let i = 0; i < lower.length; i += 1) {
    const ch = lower[i];
    const nonTerm = i + 1 < lower.length;
    if (ch === "s" && nonTerm) hazard += referenceYear <= 1835 ? 0.42 : 0.08;
    else if (ch === "f" && nonTerm) hazard += referenceYear <= 1835 ? 0.3 : 0.06;
    else if (ch === "m" || ch === "w" || ch === "d") hazard += 0.14;
    else if (ch === "c" || ch === "e" || ch === "h" || ch === "b") hazard += 0.09;
  }
  const density = hazard / Math.sqrt(lower.length);
  return Number((1 - Math.exp(-density)).toFixed(4));
}

export function damerauSimilarity(a: string, b: string): number {
  const m = a.length;
  const n = b.length;
  if (m === 0 && n === 0) return 1;
  const d: number[][] = Array.from({ length: m + 1 }, () => Array(n + 1).fill(0));
  for (let i = 0; i <= m; i += 1) d[i][0] = i;
  for (let j = 0; j <= n; j += 1) d[0][j] = j;
  for (let i = 1; i <= m; i += 1) {
    for (let j = 1; j <= n; j += 1) {
      const cost = a[i - 1] === b[j - 1] ? 0 : 1;
      let best = Math.min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + cost);
      if (i > 1 && j > 1 && a[i - 1] === b[j - 2] && a[i - 2] === b[j - 1]) {
        best = Math.min(best, d[i - 2][j - 2] + 1);
      }
      d[i][j] = best;
    }
  }
  return Number((1 - d[m][n] / Math.max(m, n)).toFixed(4));
}
