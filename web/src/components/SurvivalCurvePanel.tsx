import React, { useMemo, useState } from "react";
import { computeKaplanMeier, extractPersistenceProfiles } from "../survival_client";
import type { MultiCorpusSeriesResult } from "../types";

interface Props {
  queryData: MultiCorpusSeriesResult | null;
}

export const SurvivalCurvePanel: React.FC<Props> = ({ queryData }) => {
  const [minPpm, setMinPpm] = useState(0.05);

  const { profiles, km } = useMemo(() => {
    if (!queryData) return { profiles: [], km: [] };
    const profs = extractPersistenceProfiles(queryData.results, minPpm).filter(
      (p) => p.activeSpanYears > 0,
    );
    const curve = computeKaplanMeier(
      profs.map((p) => p.activeSpanYears),
      profs.map((p) => p.fadeEventOccurred),
    );
    return { profiles: profs, km: curve };
  }, [queryData, minPpm]);

  const width = 460;
  const height = 175;
  const pad = 28;
  const maxDur = Math.max(10, ...km.map((k) => k.duration));

  const stepPath = useMemo(() => {
    if (km.length === 0) return "";
    const toX = (d: number) => pad + (d / maxDur) * (width - 2 * pad);
    const toY = (s: number) => height - pad - s * (height - 2 * pad);
    let path = `M ${toX(0).toFixed(1)} ${toY(1).toFixed(1)}`;
    let prevS = 1;
    for (const pt of km) {
      path += ` L ${toX(pt.duration).toFixed(1)} ${toY(prevS).toFixed(1)}`;
      path += ` L ${toX(pt.duration).toFixed(1)} ${toY(pt.survival).toFixed(1)}`;
      prevS = pt.survival;
    }
    return path;
  }, [km, maxDur]);

  return (
    <section className="panel-card">
      <div className="card-header">
        <div>
          <h3>Lexical Persistence Survival (Kaplan-Meier)</h3>
          <span className="meta-line">
            Right-censored duration across corpora (`CensoredBelowThreshold` preserved)
          </span>
        </div>
        <label className="chip-input">
          Floor PPM:
          <input
            type="number"
            step="0.05"
            min="0.01"
            max="50"
            value={minPpm}
            onChange={(e) => setMinPpm(Math.max(0.01, Number(e.target.value) || 0.05))}
          />
        </label>
      </div>

      {profiles.length === 0 ? (
        <p className="muted-note">No corpus observed above {minPpm} PPM for Kaplan-Meier estimation.</p>
      ) : (
        <>
          <svg viewBox={`0 0 ${width} ${height}`} className="chart-svg" role="img" aria-label="Kaplan-Meier survival curve">
            <line x1={pad} y1={height - pad} x2={width - pad} y2={height - pad} stroke="var(--border)" />
            <line x1={pad} y1={pad} x2={pad} y2={height - pad} stroke="var(--border)" />
            {stepPath && (
              <path d={stepPath} fill="none" stroke="var(--accent)" strokeWidth="2.5" />
            )}
            <text x={pad} y={pad - 8} fontSize="11" fill="var(--text-muted)">S(t) 1.0</text>
            <text x={width - pad - 45} y={height - 8} fontSize="11" fill="var(--text-muted)">
              {maxDur} yrs
            </text>
          </svg>
          <div className="table-scroll">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Corpus</th>
                  <th>Entry Year</th>
                  <th>Last Year</th>
                  <th>Active Span</th>
                  <th>Censored Years</th>
                  <th>Outcome</th>
                </tr>
              </thead>
              <tbody>
                {profiles.map((p) => (
                  <tr key={p.corpus}>
                    <td><code>{p.corpus}</code></td>
                    <td>{p.firstObservedYear ?? "NA"}</td>
                    <td>{p.lastObservedYear ?? "NA"}</td>
                    <td>{p.activeSpanYears} yr</td>
                    <td>{p.censoredExitYears}</td>
                    <td>{p.fadeEventOccurred ? "Faded below floor" : "Right-censored persistent"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      )}
    </section>
  );
};
