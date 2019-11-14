import React, { useEffect, useState } from "react";
import { api } from "../api";
import type { CorpusId, SeriesQueryResponse } from "../types";

interface Props {
  term: string;
  corpus: CorpusId;
  startYear: number;
  endYear: number;
}

const POS_VIEWS: Array<{ view: string; label: string; color: string }> = [
  { view: "pos:noun", label: "Noun (_NOUN)", color: "#2563eb" },
  { view: "pos:verb", label: "Verb (_VERB)", color: "#16a34a" },
  { view: "pos:adj", label: "Adjective (_ADJ)", color: "#d97706" },
  { view: "pos:adv", label: "Adverb (_ADV)", color: "#9333ea" },
];

export const PosComparisonPanel: React.FC<Props> = ({ term, corpus, startYear, endYear }) => {
  const [posSeries, setPosSeries] = useState<Array<{ label: string; color: string; data: SeriesQueryResponse }>>([]);
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    const clean = term.trim();
    if (!clean || clean.includes(" ")) {
      setPosSeries([]);
      return;
    }
    let cancelled = false;
    setLoading(true);
    Promise.all(
      POS_VIEWS.map((pv) =>
        api
          .querySeries(clean, [corpus], pv.view, startYear, endYear)
          .then((res) => ({ label: pv.label, color: pv.color, data: res.data.results[0] }))
          .catch(() => null),
      ),
    )
      .then((rows) => {
        if (cancelled) return;
        setPosSeries(rows.filter((r): r is { label: string; color: string; data: SeriesQueryResponse } => r !== null && r.data !== undefined));
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [term, corpus, startYear, endYear]);

  const totalPosMatches = posSeries.reduce((acc, s) => acc + s.data.summary.total_match_count, 0);

  return (
    <section className="panel-card" aria-label="Part-of-speech segregation comparison">
      <div className="card-header">
        <div>
          <h3>Part-of-Speech Segregated Distribution (<code>{corpus}</code>)</h3>
          <p className="meta-line">
            Inspects POS-tagged buckets (Noun, Verb, Adjective, Adverb) separately from untagged <code>case_folded</code> totals to avoid double counting.
          </p>
        </div>
        {loading && <span className="meta-line">Loading POS tags...</span>}
      </div>

      {term.trim().includes(" ") ? (
        <p className="meta-line">Unigram POS breakdown is only defined for single-token queries.</p>
      ) : posSeries.length === 0 ? (
        <p className="meta-line">No POS breakdown available for the active selection.</p>
      ) : (
        <div className="pos-bars">
          {posSeries.map((row) => {
            const matches = row.data.summary.total_match_count;
            const sharePct = totalPosMatches > 0 ? (matches / totalPosMatches) * 100 : 0;
            const meanPpm = row.data.summary.mean_observed_ppm;
            return (
              <div key={row.label} className="pos-row">
                <div className="pos-label-row">
                  <span>
                    <span className="swatch" style={{ background: row.color, marginRight: 6 }} />
                    {row.label}
                  </span>
                  <span className="meta-line">
                    {matches.toLocaleString()} matches ({sharePct.toFixed(1)}%) | mean:{" "}
                    {meanPpm !== null ? `${meanPpm.toFixed(3)} ppm` : "none observed"}
                  </span>
                </div>
                <div className="pos-track">
                  <div
                    className="pos-fill"
                    style={{ width: `${Math.max(sharePct, matches > 0 ? 2 : 0)}%`, background: row.color }}
                  />
                </div>
              </div>
            );
          })}
        </div>
      )}
    </section>
  );
};
