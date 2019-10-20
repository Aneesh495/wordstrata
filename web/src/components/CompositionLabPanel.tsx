import React, { useEffect, useState } from "react";
import { api } from "../api";
import { DSL_PRESETS, validateDslSyntax } from "../dsl";
import type { CorpusId, DslEvalResult } from "../types";

interface Props {
  defaultCorpus: CorpusId;
  startYear: number;
  endYear: number;
}

export const CompositionLabPanel: React.FC<Props> = ({
  defaultCorpus,
  startYear,
  endYear,
}) => {
  const [expr, setExpr] = useState("(color + colour)");
  const [result, setResult] = useState<DslEvalResult | null>(null);
  const [error, setError] = useState<string | null>(null);

  const runEval = (targetExpr: string) => {
    const check = validateDslSyntax(targetExpr);
    if (!check.valid) {
      setError(check.error ?? "Invalid expression");
      return;
    }
    setError(null);
    api
      .compose(targetExpr, defaultCorpus, startYear, endYear)
      .then((res) => setResult(res))
      .catch((e) => setError(String(e)));
  };

  useEffect(() => {
    runEval(expr);
  }, [defaultCorpus, startYear, endYear]);

  const w = 640;
  const h = 190;
  const pad = 36;
  const vals = (result?.series ?? [])
    .filter((p) => p.status.kind === "value")
    .map((p) => (p.status as { kind: "value"; value: number }).value);
  const maxVal = Math.max(1e-6, ...vals);
  const sx = (yr: number) =>
    pad + ((yr - startYear) / Math.max(1, endYear - startYear)) * (w - pad * 2);
  const sy = (v: number) => h - pad - (v / maxVal) * (h - pad * 2);

  // Build gap-aware segments for composite series
  const segments: Array<Array<{ year: number; value: number }>> = [];
  let cur: Array<{ year: number; value: number }> = [];
  for (const pt of result?.series ?? []) {
    if (pt.status.kind === "value") {
      cur.push({ year: pt.year, value: pt.status.value });
    } else if (cur.length > 0) {
      segments.push(cur);
      cur = [];
    }
  }
  if (cur.length > 0) segments.push(cur);

  return (
    <div className="panel-card">
      <h3>Ngram Algebra &amp; Composition Lab</h3>
      <form
        className="search-row"
        onSubmit={(e) => {
          e.preventDefault();
          runEval(expr);
        }}
      >
        <input
          type="text"
          value={expr}
          onChange={(e) => setExpr(e.target.value)}
          className="term-input"
          aria-label="Ngram composition DSL expression"
        />
        <button type="submit" className="primary-btn">
          Evaluate DSL
        </button>
      </form>
      <div className="guided-row">
        {DSL_PRESETS.map((p) => (
          <button
            key={p.label}
            type="button"
            className="chip-btn"
            onClick={() => {
              setExpr(p.expr);
              runEval(p.expr);
            }}
          >
            {p.label}
          </button>
        ))}
      </div>

      {error && <div className="alert-error" style={{ marginTop: 8 }}>{error}</div>}

      {result && (
        <div style={{ marginTop: 10 }}>
          <div className="meta-line">
            AST: <code>{result.normalized_ast}</code> | Observed: {result.observed_years} | Censored:{" "}
            {result.censored_years} | Unavailable: {result.unavailable_years}
          </div>
          <svg viewBox={`0 0 ${w} ${h}`} className="sub-svg">
            <line x1={pad} y1={h - pad} x2={w - pad} y2={h - pad} stroke="#64748b" />
            <line x1={pad} y1={pad} x2={pad} y2={h - pad} stroke="#64748b" />
            {segments.map((seg, i) => {
              if (seg.length < 2) return null;
              const d = seg
                .map((p, idx) => `${idx === 0 ? "M" : "L"}${sx(p.year).toFixed(1)},${sy(p.value).toFixed(1)}`)
                .join(" ");
              return <path key={i} d={d} fill="none" stroke="#0f766e" strokeWidth={2} />;
            })}
            <text x={pad} y={h - 10} className="axis-label">{startYear}</text>
            <text x={w - pad} y={h - 10} textAnchor="end" className="axis-label">{endYear}</text>
          </svg>
        </div>
      )}
    </div>
  );
};
