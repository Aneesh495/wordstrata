import React, { useEffect, useState } from "react";
import type { CorpusId } from "../types";
import {
  checkCapitonymCollisionRisk,
  fetchLexicalWave,
  formatArchetypeLabel,
  type LexicalWaveReport,
} from "../wave_client";

interface Props {
  term: string;
  corpus: CorpusId;
  startYear: number;
  endYear: number;
}

export const LexicalWavePanel: React.FC<Props> = ({
  term,
  corpus,
  startYear,
  endYear,
}) => {
  const [wave, setWave] = useState<LexicalWaveReport | null>(null);
  const [err, setErr] = useState<string | null>(null);

  useEffect(() => {
    if (!term.trim()) return;
    let cancelled = false;
    fetchLexicalWave(term, corpus, startYear, endYear)
      .then((d) => {
        if (!cancelled) {
          setWave(d);
          setErr(null);
        }
      })
      .catch((e: Error) => {
        if (!cancelled) setErr(e.message);
      });
    return () => {
      cancelled = true;
    };
  }, [term, corpus, startYear, endYear]);

  const capRisk = checkCapitonymCollisionRisk(term);

  return (
    <section className="panel-card">
      <div className="card-header">
        <div>
          <h3>Lexical Diffusion Wave &amp; Capitonym Risk</h3>
          <span className="meta-line">{capRisk.note}</span>
        </div>
        {wave && (
          <span className="status-chip">
            Archetype: <strong>{formatArchetypeLabel(wave.archetype)}</strong>
          </span>
        )}
      </div>

      {capRisk.highRisk && (
        <div className="alert-warn" style={{ marginBottom: "0.75rem" }}>
          Case-folding warning: verify Strict Surface vs Case Folded views for &ldquo;{term}&rdquo;.
        </div>
      )}

      {err && <p className="muted-note">Wave summary unavailable: {err}</p>}
      {wave && (
        <div className="metrics-grid">
          <div className="metric-box">
            <span className="metric-label">Observed Onset / Peak</span>
            <strong>
              {wave.onset_year ?? "NA"} &rarr; {wave.peak_year ?? "NA"}
            </strong>
          </div>
          <div className="metric-box">
            <span className="metric-label">Takeoff CAGR</span>
            <strong>
              {wave.takeoff_cagr_pct !== null ? `${wave.takeoff_cagr_pct.toFixed(2)}%/yr` : "NA"}
            </strong>
          </div>
          <div className="metric-box">
            <span className="metric-label">Post-Peak CAGR</span>
            <strong>
              {wave.post_peak_cagr_pct !== null
                ? `${wave.post_peak_cagr_pct.toFixed(2)}%/yr`
                : "NA"}
            </strong>
          </div>
          <div className="metric-box">
            <span className="metric-label">Burstiness CV / Peaks</span>
            <strong>
              {wave.burstiness_cv.toFixed(2)} / {wave.local_peaks_count}
            </strong>
          </div>
          <div className="metric-box">
            <span className="metric-label">Post-Peak Half-Life</span>
            <strong>
              {wave.half_life_after_peak_years !== null
                ? `${wave.half_life_after_peak_years} yrs`
                : "Persistent"}
            </strong>
          </div>
        </div>
      )}
    </section>
  );
};
