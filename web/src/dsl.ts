export interface DslValidation {
  valid: boolean;
  error?: string;
}

export const DSL_PRESETS = [
  { label: "Spelling Sum (color + colour)", expr: "(color + colour)" },
  { label: "US/GB Share (color / (color + colour))", expr: "(color / (color + colour))" },
  { label: "POS Disambiguation (tackle_NOUN / tackle_VERB)", expr: "(tackle_NOUN / tackle_VERB)" },
  { label: "Cross-Corpus Ratio (freedom US / GB)", expr: "(freedom:eng-us-2020 / freedom:eng-gb-2020)" },
  { label: "Phrase Ratio (nursery school / kindergarten)", expr: "([nursery school] / kindergarten)" },
];

/**
 * Lightweight client-side pre-flight check matching backend DSL invariants so invalid
 * expressions (unbalanced parens, empty input) fail immediately with helpful guidance.
 */
export function validateDslSyntax(expr: string): DslValidation {
  const trimmed = expr.trim();
  if (!trimmed) {
    return { valid: false, error: "Expression cannot be empty." };
  }
  let depth = 0;
  let inBracket = false;
  for (const ch of trimmed) {
    if (ch === "[") {
      if (inBracket) return { valid: false, error: "Nested '[' is not permitted." };
      inBracket = true;
    } else if (ch === "]") {
      if (!inBracket) return { valid: false, error: "Unmatched ']'." };
      inBracket = false;
    } else if (!inBracket) {
      if (ch === "(") depth++;
      else if (ch === ")") {
        depth--;
        if (depth < 0) return { valid: false, error: "Unexpected ')'." };
      }
    }
  }
  if (inBracket) return { valid: false, error: "Unclosed '['." };
  if (depth !== 0) return { valid: false, error: "Unbalanced parentheses." };
  return { valid: true };
}
