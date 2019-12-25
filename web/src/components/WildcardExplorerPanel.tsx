import React, { useEffect, useState } from "react";
import { api } from "../api";
import type { CorpusId, WildcardQueryResult } from "../types";

interface Props {
  defaultCorpus: CorpusId;
  startYear: number;
  endYear: number;
  onSelectTerm: (term: string) => void;
}

const PRESET_PATTERNS = ["cyber*", "*ization", "micro*", "col*r"];

export const WildcardExplorerPanel: React.FC<Props> = ({
  defaultCorpus,
  startYear,
  endYear,
  onSelectTerm,
}) => {
  const [pattern, setPattern] = useState("cyber*");
  const [res, setRes] = useState<WildcardQueryResult | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);

  const runSearch = (pat: string) => {
    const clean = pat.trim();
    if (!clean) return;
    setLoading(true);
    setErr(null);
    api
      .wildcard(clean, defaultCorpus, startYear, endYear, 15)
      .then((d) => setRes(d))
      .catch((e) => setErr(String(e)))
      .finally(() => setLoading(false));
  };

  useEffect(() => {
    runSearch(pattern);
  }, [defaultCorpus, startYear, endYear]);

  return (
    <section className="panel-card" aria-label="Wildcard and affix family pattern search">
      <div className="card-header">
        <div>
          <h3>Wildcard &amp; Affix Cohort Explorer (<code>{defaultCorpus}</code>)</h3>
          <p className="meta-line">
            Bounded pattern matching (<code>*</code>, <code>?</code>) ranking attested lexicon stems by corpus volume without collapsing variants.
          </p>
        </div>
        {loading && <span className="meta-line">Scanning trie...</span>}
      </div>

      <form
        className="search-row"
        onSubmit={(e) => {
          e.preventDefault();
          runSearch(pattern);
        }}
      >
        <input
          type="text"
          value={pattern}
          onChange={(e) => setPattern(e.target.value)}
          className="term-input"
          aria-label="Wildcard lexicon pattern"
          placeholder="e.g. cyber*, *ization, col?r"
        />
        <button type="submit" className="primary-btn">
          Scan Wildcard
        </button>
      </form>

      <div className="guided-row">
        {PRESET_PATTERNS.map((pat) => (
          <button
            key={pat}
            type="button"
            className="chip-btn"
            onClick={() => {
              setPattern(pat);
              runSearch(pat);
            }}
          >
            {pat}
          </button>
        ))}
      </div>

      {err && <div className="alert-error">{err}</div>}

      {res && (
        <div className="table-scroll">
          <table className="data-table">
            <thead>
              <tr>
                <th>Lexicon Form</th>
                <th>Matches</th>
                <th>Volumes</th>
                <th>Mean PPM</th>
                <th>Peak (Yr)</th>
                <th>Cohort Share</th>
              </tr>
            </thead>
            <tbody>
              {res.matches.map((m) => (
                <tr key={m.term}>
                  <td>
                    <button type="button" className="chip-btn" onClick={() => onSelectTerm(m.term)}>
                      {m.term}
                    </button>
                  </td>
                  <td>{m.total_match_count.toLocaleString()}</td>
                  <td>{m.total_volume_count.toLocaleString()}</td>
                  <td>{m.mean_observed_ppm !== null ? m.mean_observed_ppm.toFixed(3) : "none"}</td>
                  <td>{m.peak_ppm !== null ? `${m.peak_ppm.toFixed(3)} (${m.peak_year})` : "none"}</td>
                  <td>{(m.share_of_matched_mass * 100).toFixed(1)}%</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
};
