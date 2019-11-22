import type { AnnualObservation, SeriesQueryResponse } from "./types";

export interface DslValidationIssue {
  code: string;
  message: string;
  severity: "error" | "warning";
}

export interface ParsedDslPlan {
  raw: string;
  normalized: string;
  referencedTerms: string[];
  corporaExplicit: string[];
  hasDivisionByPossiblyCensoredDenominator: boolean;
  issues: DslValidationIssue[];
}

const TOKEN_SPEC_RE = /term\(\s*"([^"]+)"(?:\s*,\s*([^)]+))?\s*\)/gi;

/**
 * Validates Wordstrata Ngram Algebra expressions before dispatch so denominator
 * divisions, unbalanced parentheses, and overlapping corpus mixes surface warnings early.
 */
export function validateDslExpression(expr: string): ParsedDslPlan {
  const trimmed = expr.trim();
  const issues: DslValidationIssue[] = [];
  if (!trimmed) {
    issues.push({
      code: "EMPTY_EXPR",
      message: "Expression cannot be blank.",
      severity: "error",
    });
    return {
      raw: expr,
      normalized: "",
      referencedTerms: [],
      corporaExplicit: [],
      hasDivisionByPossiblyCensoredDenominator: false,
      issues,
    };
  }

  let depth = 0;
  for (const ch of trimmed) {
    if (ch === "(") depth += 1;
    else if (ch === ")") depth -= 1;
    if (depth < 0) break;
  }
  if (depth !== 0) {
    issues.push({
      code: "UNBALANCED_PARENS",
      message: "Parentheses are unbalanced.",
      severity: "error",
    });
  }

  const terms: string[] = [];
  const corpora: string[] = [];
  let match: RegExpExecArray | null;
  TOKEN_SPEC_RE.lastIndex = 0;
  while ((match = TOKEN_SPEC_RE.exec(trimmed)) !== null) {
    terms.push(match[1].toLowerCase().trim());
    const opts = match[2] ?? "";
    const corpusMatch = /corpus\s*=\s*"([^"]+)"/i.exec(opts);
    if (corpusMatch) {
      corpora.push(corpusMatch[1].trim());
    }
  }

  if (terms.length === 0) {
    issues.push({
      code: "NO_TERM_NODE",
      message: 'Include at least one term("...") node in the composition expression.',
      severity: "error",
    });
  }

  const hasDiv = /\/\s*(?:\(|term\()/i.test(trimmed);
  if (hasDiv) {
    issues.push({
      code: "CENSORED_DENOMINATOR_PROPAGATION",
      message:
        "Division suppresses years where the denominator term is CensoredBelowThreshold or zero (never silent Inf/NaN).",
      severity: "warning",
    });
  }

  const uniqueCorpora = [...new Set(corpora)];
  if (uniqueCorpora.includes("eng-2020") && (uniqueCorpora.includes("eng-us-2020") || uniqueCorpora.includes("eng-gb-2020"))) {
    issues.push({
      code: "CORPUS_OVERLAP",
      message: "Combining eng-2020 with eng-us-2020/eng-gb-2020 mixes non-disjoint subcorpora.",
      severity: "warning",
    });
  }

  return {
    raw: expr,
    normalized: trimmed.replace(/\s+/g, " "),
    referencedTerms: [...new Set(terms)],
    corporaExplicit: uniqueCorpora,
    hasDivisionByPossiblyCensoredDenominator: hasDiv,
    issues,
  };
}

export function buildBibtexCitation(term: string, corpus: string, lexiconSha: string): string {
  const key = `wordstrata_${term.replace(/[^a-z0-9]+/gi, "_").toLowerCase()}`;
  return [
    `@misc{${key},`,
    `  title = {Wordstrata Diachronic Query: ${term} (${corpus})},`,
    `  note = {Lexicon SHA-256: ${lexiconSha.slice(0, 16)}; strict 4-state observability preserved},`,
    `  year = {2026}`,
    `}`,
  ].join("\n");
}

export function summarizeStatusVector(series: AnnualObservation[]): {
  observed: number;
  censored: number;
  unavailable: number;
  measurableZero: number;
} {
  let observed = 0;
  let censored = 0;
  let unavailable = 0;
  let measurableZero = 0;
  for (const pt of series) {
    if (pt.status.status === "observed") observed += 1;
    else if (pt.status.status === "censored_below_threshold") censored += 1;
    else if (pt.status.status === "measurable_zero") measurableZero += 1;
    else unavailable += 1;
  }
  return { observed, censored, unavailable, measurableZero };
}

export function computeRatioBetweenSeries(
  numSeries: SeriesQueryResponse,
  denSeries: SeriesQueryResponse,
): Array<{ year: number; ratio: number | null; state: string }> {
  const denByYear = new Map<number, AnnualObservation>();
  for (const d of denSeries.series) denByYear.set(d.year, d);

  const out: Array<{ year: number; ratio: number | null; state: string }> = [];
  for (const n of numSeries.series) {
    const d = denByYear.get(n.year);
    if (!d) {
      out.push({ year: n.year, ratio: null, state: "unavailable" });
      continue;
    }
    if (n.status.status !== "observed" || d.status.status !== "observed" || d.status.ppm <= 0) {
      const state =
        n.status.status === "censored_below_threshold" || d.status.status === "censored_below_threshold"
          ? "censored"
          : "unavailable";
      out.push({ year: n.year, ratio: null, state });
      continue;
    }
    out.push({
      year: n.year,
      ratio: n.status.ppm / d.status.ppm,
      state: "observed",
    });
  }
  return out;
}
