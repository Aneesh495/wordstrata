import React, { useEffect, useState } from "react";
import {
  fetchPosDrift,
  POS_TAG_COLORS,
  summarizePosDrift,
  type PosDistributionReport,
} from "../pos_drift_client";
import type { CorpusId } from "../types";

interface Props {
  term: string;
  corpus: CorpusId;
  startYear: number;
  endYear: number;
}

const TAG_ORDER = ["NOUN", "VERB", "ADJ", "ADV", "PROPN"];

export const PosDriftPanel: React.FC<Props> = ({ term, corpus, startYear, endYear }) => {
  const [report, setReport] = useState<PosDistributionReport | null>(null);
  const [err, setErr] = useState<string | null>(null);

  useEffect(() => {
    if (!term.trim() || term.includes(" ")) {
      setReport(null);
      return;
    }
    let cancelled = false;
    fetchPosDrift(term, corpus, startYear, endYear)
      .then((d) => {
        if (!cancelled) {
          setReport(d);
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

  const meta = summarizePosDrift(report);
  const decSlice = (report?.decades ?? []).slice(-14);
  const barW = 24;
  const gap = 8;
  const svgW = Math.max(300, decSlice.length * (barW + gap) + 32);
  const svgH = 165;

  return (
    <section className="panel-card">
      <div className="card-header">
        <div>
          <h3>Segregated Part-of-Speech Entropy &amp; Nominalization</h3>
          <span className="meta-line">
            Strict POS views (`_NOUN`, `_VERB`, `_ADJ`, `_ADV`, `_PROPN`): {meta.nounDirectionLabel}
          </span>
        </div>
        {report?.dominant_pos && (
          <span className="status-chip">
            Dominant: <strong>{report.dominant_pos}</strong> | H={report.mean_entropy_bits.toFixed(2)} bits
          </span>
        )}
      </div>
      {err && <p className="muted-note">POS drift unavailable: {err}</p>}
      {!err && decSlice.length === 0 && (
        <p className="muted-note">
          No POS-segregated observations indexed for &ldquo;{term}&rdquo; in <code>{corpus}</code>.
        </p>
      )}
      {decSlice.length > 0 && (
        <>
          <svg viewBox={`0 0 ${svgW} ${svgH}`} className="chart-svg" role="img" aria-label="Stacked decade POS distribution">
            {decSlice.map((dec, idx) => {
              const x = 16 + idx * (barW + gap);
              let yCursor = svgH - 26;
              return (
                <g key={dec.decade}>
                  {TAG_ORDER.map((tag) => {
                    const share = dec.shares[tag] ?? 0;
                    const h = share * (svgH - 42);
                    yCursor -= h;
                    return h > 0.5 ? (
                      <rect
                        key={tag}
                        x={x}
                        y={yCursor}
                        width={barW}
                        height={h}
                        fill={POS_TAG_COLORS[tag] ?? "#64748b"}
                      >
                        <title>{`${dec.decade}s ${tag}: ${(share * 100).toFixed(1)}%`}</title>
                      </rect>
                    ) : null;
                  })}
                  <text x={x + 2} y={svgH - 8} fontSize="9" fill="var(--text-muted)">
                    {String(dec.decade).slice(-2)}s
                  </text>
                </g>
              );
            })}
          </svg>
          <div className="summary-strip" style={{ marginTop: "0.5rem" }}>
            {TAG_ORDER.map((tag) => (
              <span key={tag} className="status-chip">
                <span
                  style={{
                    display: "inline-block",
                    width: 8,
                    height: 8,
                    borderRadius: 2,
                    background: POS_TAG_COLORS[tag],
                    marginRight: 5,
                  }}
                />
                {tag}
              </span>
            ))}
          </div>
        </>
      )}
    </section>
  );
};
