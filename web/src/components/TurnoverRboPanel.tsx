import React, { useEffect, useMemo, useState } from "react";
import { api } from "../api";
import { computeZipfRbo } from "../rbo_client";
import type { CorpusId, ZipfRankEntry } from "../types";

interface Props {
  corpusA: CorpusId;
  corpusB: CorpusId;
  onSelectTerm?: (term: string) => void;
}

export const TurnoverRboPanel: React.FC<Props> = ({
  corpusA,
  corpusB,
  onSelectTerm,
}) => {
  const [rowsA, setRowsA] = useState<ZipfRankEntry[]>([]);
  const [rowsB, setRowsB] = useState<ZipfRankEntry[]>([]);
  const [pParam, setPParam] = useState(0.9);

  useEffect(() => {
    let cancelled = false;
    Promise.all([api.zipf(corpusA, 120), api.zipf(corpusB, 120)])
      .then(([ra, rb]) => {
        if (!cancelled) {
          setRowsA(ra.rows ?? []);
          setRowsB(rb.rows ?? []);
        }
      })
      .catch(() => {});
    return () => {
      cancelled = true;
    };
  }, [corpusA, corpusB]);

  const overlap = useMemo(() => computeZipfRbo(rowsA, rowsB, pParam), [rowsA, rowsB, pParam]);

  return (
    <section className="panel-card">
      <div className="card-header">
        <div>
          <h3>Cross-Corpus Rank-Biased Overlap (RBO)</h3>
          <span className="meta-line">
            Top-{overlap.depth || 120} lexicon overlap between <code>{corpusA}</code> and <code>{corpusB}</code>
          </span>
        </div>
        <label className="chip-input">
          RBO p:
          <input
            type="number"
            min={0.5}
            max={0.98}
            step={0.05}
            value={pParam}
            onChange={(e) => setPParam(Math.max(0.5, Math.min(0.98, Number(e.target.value) || 0.9)))}
          />
        </label>
      </div>
      <div className="metrics-grid">
        <div className="metric-box">
          <span className="metric-label">RBO Similarity</span>
          <strong>{overlap.rboScore.toFixed(3)}</strong>
        </div>
        <div className="metric-box">
          <span className="metric-label">Jaccard Top-K</span>
          <strong>{overlap.jaccard.toFixed(3)}</strong>
        </div>
        <div className="metric-box">
          <span className="metric-label">Shared Head Terms</span>
          <strong>{overlap.sharedTerms} / {overlap.depth}</strong>
        </div>
      </div>
      {(overlap.exclusiveA.length > 0 || overlap.exclusiveB.length > 0) && (
        <div className="summary-strip" style={{ marginTop: "0.75rem" }}>
          {overlap.exclusiveA.map((w) => (
            <button
              key={`a-${w}`}
              type="button"
              className="chip-btn"
              onClick={() => onSelectTerm?.(w)}
            >
              {corpusA}: {w}
            </button>
          ))}
          {overlap.exclusiveB.map((w) => (
            <button
              key={`b-${w}`}
              type="button"
              className="chip-btn"
              onClick={() => onSelectTerm?.(w)}
            >
              {corpusB}: {w}
            </button>
          ))}
        </div>
      )}
    </section>
  );
};
