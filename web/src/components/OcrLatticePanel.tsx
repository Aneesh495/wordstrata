import React, { useMemo, useState } from "react";
import {
  damerauSimilarity,
  generateClientOcrCandidates,
  scoreClientOcrRisk,
} from "../ocr_client";

interface Props {
  term: string;
  onSelectTerm: (t: string) => void;
}

export const OcrLatticePanel: React.FC<Props> = ({ term, onSelectTerm }) => {
  const [editDepth, setEditDepth] = useState(1);
  const clean = term.trim().split(/\s+/)[0] ?? "";

  const candidates = useMemo(
    () => (clean ? generateClientOcrCandidates(clean, editDepth) : []),
    [clean, editDepth],
  );
  const risk1815 = useMemo(() => scoreClientOcrRisk(clean, 1815), [clean]);
  const risk1960 = useMemo(() => scoreClientOcrRisk(clean, 1960), [clean]);

  return (
    <section className="panel-card" aria-label="Historical OCR confusable lattice generator">
      <div className="card-header">
        <div>
          <h3>Historical OCR &amp; Medial-s Confusable Lattice (<code>{clean || "none"}</code>)</h3>
          <p className="meta-line">
            Susceptibility index: 1815={risk1815} vs 1960={risk1960} (high pre-1835 risk indicates long-s/f optical leakage).
          </p>
        </div>
        <select
          aria-label="OCR lattice depth"
          value={editDepth}
          onChange={(e) => setEditDepth(Number(e.target.value))}
        >
          <option value={1}>1 substitution</option>
          <option value={2}>Up to 2 substitutions</option>
        </select>
      </div>

      {candidates.length === 0 ? (
        <p className="meta-line">No optical confusable edits generated for this token.</p>
      ) : (
        <div className="table-scroll">
          <table className="data-table">
            <thead>
              <tr>
                <th>Candidate Form</th>
                <th>Optical Edits</th>
                <th>Similarity</th>
                <th>Likelihood Weight</th>
              </tr>
            </thead>
            <tbody>
              {candidates.slice(0, 8).map((c) => (
                <tr key={c.candidate}>
                  <td>
                    <button type="button" className="chip-btn" onClick={() => onSelectTerm(c.candidate)}>
                      {c.candidate}
                    </button>
                  </td>
                  <td><code>{c.rulesApplied.join(", ")}</code></td>
                  <td>{damerauSimilarity(clean, c.candidate)}</td>
                  <td>{c.likelihoodWeight}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
};
