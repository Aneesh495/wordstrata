import React, { useEffect, useState } from "react";
import { api } from "../api";
import type { CorpusAuditResponse, CorpusId } from "../types";

interface Props {
  corpus: CorpusId;
}

export const CorpusAuditPanel: React.FC<Props> = ({ corpus }) => {
  const [audit, setAudit] = useState<CorpusAuditResponse | null>(null);
  const [err, setErr] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    api
      .audit(corpus)
      .then((res) => {
        if (!cancelled) {
          setAudit(res);
          setErr(null);
        }
      })
      .catch((e) => {
        if (!cancelled) setErr(String(e));
      });
    return () => {
      cancelled = true;
    };
  }, [corpus]);

  const ben = audit?.benford_top_terms;
  const w = 520;
  const h = 175;
  const padL = 40;
  const padR = 14;
  const padT = 16;
  const padB = 26;
  const plotW = w - padL - padR;
  const plotH = h - padT - padB;
  const maxP = ben ? Math.max(...ben.observed_proportions, ...ben.expected_benford, 0.35) : 0.35;

  return (
    <section className="panel-card" aria-label="Corpus Benford integrity audit">
      <div className="card-header">
        <div>
          <h3>Benford First-Digit Integrity Audit (<code>{corpus}</code>)</h3>
          {audit ? (
            <p className="meta-line">
              Top-{ben?.total_counts_checked ?? 0} series | MAD: {ben?.mean_abs_deviation.toFixed(4)} |{" "}
              Observations: {audit.observations.toLocaleString()} ({audit.denominator_years} denominator yrs)
            </p>
          ) : (
            <p className="meta-line">Auditing count scaling conformance...</p>
          )}
        </div>
      </div>

      {err && <div className="alert-error">{err}</div>}

      {ben && ben.total_counts_checked > 0 && (
        <>
          <svg viewBox={`0 0 ${w} ${h}`} className="sub-svg" role="img" aria-label="Benford observed vs expected bars">
            <line x1={padL} y1={padT + plotH} x2={padL + plotW} y2={padT + plotH} stroke="#94a3b8" />
            <line x1={padL} y1={padT} x2={padL} y2={padT + plotH} stroke="#94a3b8" />
            {Array.from({ length: 9 }, (_, idx) => {
              const slotW = plotW / 9;
              const gx = padL + idx * slotW + 6;
              const bw = Math.max((slotW - 14) / 2, 6);
              const obsP = ben.observed_proportions[idx] ?? 0;
              const expP = ben.expected_benford[idx] ?? 0;
              const hObs = (obsP / maxP) * plotH;
              const hExp = (expP / maxP) * plotH;
              return (
                <g key={idx}>
                  <rect
                    x={gx}
                    y={padT + plotH - hObs}
                    width={bw}
                    height={hObs}
                    fill="#2563eb"
                    opacity="0.88"
                  >
                    <title>Digit {idx + 1} Observed: {(obsP * 100).toFixed(1)}%</title>
                  </rect>
                  <rect
                    x={gx + bw + 2}
                    y={padT + plotH - hExp}
                    width={bw}
                    height={hExp}
                    fill="#94a3b8"
                    opacity="0.7"
                  >
                    <title>Digit {idx + 1} Expected: {(expP * 100).toFixed(1)}%</title>
                  </rect>
                  <text x={gx + bw} y={h - 6} className="axis-label" textAnchor="middle">
                    {idx + 1}
                  </text>
                </g>
              );
            })}
            <text x={4} y={padT + 10} className="axis-label">
              {(maxP * 100).toFixed(0)}%
            </text>
          </svg>
          <div className="legend-row">
            <span className="legend-chip">
              <span className="swatch" style={{ background: "#2563eb" }} /> Observed Leading Digit
            </span>
            <span className="legend-chip">
              <span className="swatch" style={{ background: "#94a3b8" }} /> Expected Benford Law
            </span>
          </div>
        </>
      )}
    </section>
  );
};
