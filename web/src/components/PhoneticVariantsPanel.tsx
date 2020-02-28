import React, { useEffect, useState } from "react";
import { api } from "../api";
import type { PhoneticsResponse } from "../types";

interface Props {
  term: string;
  onSelectTerm: (t: string) => void;
}

export const PhoneticVariantsPanel: React.FC<Props> = ({ term, onSelectTerm }) => {
  const [data, setData] = useState<PhoneticsResponse | null>(null);

  useEffect(() => {
    const clean = term.trim();
    if (!clean || clean.includes(" ")) {
      setData(null);
      return;
    }
    let cancelled = false;
    api
      .phonetics(clean, 14)
      .then((res) => {
        if (!cancelled) setData(res);
      })
      .catch(() => {
        if (!cancelled) setData(null);
      });
    return () => {
      cancelled = true;
    };
  }, [term]);

  return (
    <section className="panel-card" aria-label="Phonetic Soundex and Metaphone neighborhood">
      <div className="card-header">
        <div>
          <h3>Phonetic Homophone &amp; Spelling Neighborhood</h3>
          {data ? (
            <p className="meta-line">
              Query <code>{data.query}</code> | Soundex: <code>{data.soundex}</code> | Metaphone: <code>{data.metaphone}</code>
            </p>
          ) : (
            <p className="meta-line">Single-token Soundex/Metaphone lookup across 260k harmonized lexicon entries.</p>
          )}
        </div>
      </div>

      {data && data.matches.length > 0 && (
        <div className="top-terms-chips">
          {data.matches.map((m) => (
            <button
              key={m.term}
              type="button"
              className="chip-btn"
              onClick={() => onSelectTerm(m.term)}
              title={`Soundex ${m.soundex} | Metaphone ${m.metaphone} (${m.category})`}
            >
              {m.term} {m.exact_metaphone ? "*" : ""}
            </button>
          ))}
        </div>
      )}
    </section>
  );
};
