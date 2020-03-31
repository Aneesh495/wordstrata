import React, { useMemo, useState } from "react";
import { detectHampelAnomalies } from "../anomaly_client";
import type { MultiCorpusSeriesResult } from "../types";

interface Props {
  queryData: MultiCorpusSeriesResult | null;
}

export const AnomalyAuditPanel: React.FC<Props> = ({ queryData }) => {
  const [zThresh, setZThresh] = useState(3.5);

  const anomalies = useMemo(() => {
    if (!queryData) return [];
    return detectHampelAnomalies(queryData.results, 4, zThresh, 10);
  }, [queryData, zThresh]);

  return (
    <section className="panel-card">
      <div className="card-header">
        <div>
          <h3>Hampel MAD Anomaly &amp; Volume Spike Audit</h3>
          <span className="meta-line">
            Rolling robust z-score flags transient reprints (high matches/volume) vs broad surges
          </span>
        </div>
        <label className="chip-input">
          |z| &ge;
          <input
            type="number"
            step="0.5"
            min="2.0"
            max="12.0"
            value={zThresh}
            onChange={(e) => setZThresh(Math.max(2, Number(e.target.value) || 3.5))}
          />
        </label>
      </div>
      {anomalies.length === 0 ? (
        <p className="muted-note">
          No rolling Hampel outliers detected above |z| &ge; {zThresh.toFixed(1)} across Observed years.
        </p>
      ) : (
        <div className="table-scroll">
          <table className="data-table">
            <thead>
              <tr>
                <th>Corpus</th>
                <th>Year</th>
                <th>PPM</th>
                <th>Local Median</th>
                <th>MAD z</th>
                <th>Match/Vol</th>
                <th>Flag</th>
              </tr>
            </thead>
            <tbody>
              {anomalies.map((a, idx) => (
                <tr key={`${a.corpus}-${a.year}-${idx}`}>
                  <td><code>{a.corpus}</code></td>
                  <td>{a.year}</td>
                  <td>{a.ppm.toFixed(3)}</td>
                  <td>{a.windowMedianPpm.toFixed(3)}</td>
                  <td>{a.madZScore >= 0 ? "+" : ""}{a.madZScore.toFixed(2)}</td>
                  <td>{a.matchPerVolumeRatio.toFixed(2)}</td>
                  <td>{a.artifactWarning ? "Reprint spike risk" : "Organic shift"}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
};
