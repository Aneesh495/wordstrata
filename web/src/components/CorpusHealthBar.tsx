import React, { useEffect, useState } from "react";
import type { CorpusId } from "../types";

export interface RegisterRichnessSnapshot {
  corpus: string;
  head_terms_sampled: number;
  richness: {
    unique_types_v: number;
    shannon_entropy_bits: number;
    yule_k: number;
    simpson_d: number;
    herdan_c: number;
  };
}

interface Props {
  corpus: CorpusId;
}

export const CorpusHealthBar: React.FC<Props> = ({ corpus }) => {
  const [snap, setSnap] = useState<RegisterRichnessSnapshot | null>(null);

  useEffect(() => {
    let cancelled = false;
    fetch(`/api/v1/register-stats?corpus=${encodeURIComponent(corpus)}&limit=200`)
      .then((r) => (r.ok ? r.json() : null))
      .then((d) => {
        if (!cancelled && d) setSnap(d);
      })
      .catch(() => {});
    return () => {
      cancelled = true;
    };
  }, [corpus]);

  if (!snap) return null;

  return (
    <section className="panel-card">
      <div className="card-header">
        <div>
          <h3>Corpus Head Richness &amp; Register Entropy</h3>
          <span className="meta-line">
            Top-{snap.head_terms_sampled} Zipf vocabulary diversity indices for <code>{corpus}</code>
          </span>
        </div>
      </div>
      <div className="metrics-grid">
        <div className="metric-box">
          <span className="metric-label">Shannon Entropy</span>
          <strong>{snap.richness.shannon_entropy_bits.toFixed(2)} bits</strong>
        </div>
        <div className="metric-box">
          <span className="metric-label">Yule&apos;s K</span>
          <strong>{snap.richness.yule_k.toFixed(1)}</strong>
        </div>
        <div className="metric-box">
          <span className="metric-label">Simpson D</span>
          <strong>{snap.richness.simpson_d.toFixed(4)}</strong>
        </div>
        <div className="metric-box">
          <span className="metric-label">Herdan C</span>
          <strong>{snap.richness.herdan_c.toFixed(3)}</strong>
        </div>
      </div>
    </section>
  );
};
