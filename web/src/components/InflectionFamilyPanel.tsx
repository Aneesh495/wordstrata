import React, { useEffect, useState } from "react";
import { api } from "../api";
import type { CorpusId, InflectionBreakdown } from "../types";

interface Props {
  term: string;
  corpus: CorpusId;
  startYear: number;
  endYear: number;
  onSelectTerm: (term: string) => void;
}

export const InflectionFamilyPanel: React.FC<Props> = ({
  term,
  corpus,
  startYear,
  endYear,
  onSelectTerm,
}) => {
  const [data, setData] = useState<InflectionBreakdown | null>(null);
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    const clean = term.trim();
    if (!clean || clean.includes(" ")) {
      setData(null);
      return;
    }
    let cancelled = false;
    setLoading(true);
    api
      .inflections(clean, corpus, startYear, endYear)
      .then((d) => {
        if (!cancelled) setData(d);
      })
      .catch(() => {
        if (!cancelled) setData(null);
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [term, corpus, startYear, endYear]);

  return (
    <section className="panel-card" aria-label="Morphological inflection and spelling breakdown">
      <div className="card-header">
        <div>
          <h3>Inflection &amp; Variant Decomposition (<code>{term}</code>)</h3>
          <p className="meta-line">
            Shows exact match distribution across inflections and spelling counterparts without silently merging unrelated forms.
          </p>
        </div>
        {loading && <span className="meta-line">Decomposing...</span>}
      </div>

      {!data || data.forms.length === 0 ? (
        <p className="meta-line">No inflection expansion available for multiword or empty queries.</p>
      ) : (
        <div className="cat-bars">
          {data.forms.slice(0, 8).map((f) => {
            const pct = f.family_share * 100;
            return (
              <div key={f.form} className="cat-row">
                <button type="button" className="chip-btn" onClick={() => onSelectTerm(f.form)}>
                  {f.form}
                </button>
                <div className="cat-track">
                  <div className="cat-fill" style={{ width: `${Math.max(pct, f.total_match_count > 0 ? 2 : 0)}%` }} />
                </div>
                <span>{pct.toFixed(1)}%</span>
              </div>
            );
          })}
        </div>
      )}
    </section>
  );
};
