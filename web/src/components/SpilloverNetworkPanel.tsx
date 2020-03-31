import React, { useMemo } from "react";
import { analyzeCorpusSpillovers } from "../spillover_calc";
import type { MultiCorpusSeriesResult } from "../types";

interface Props {
  queryData: MultiCorpusSeriesResult | null;
}

export const SpilloverNetworkPanel: React.FC<Props> = ({ queryData }) => {
  const summary = useMemo(() => {
    if (!queryData || queryData.results.length < 2) return null;
    return analyzeCorpusSpillovers(queryData.results);
  }, [queryData]);

  return (
    <section className="panel-card">
      <div className="card-header">
        <div>
          <h3>Directed Lead-Lag Spillover Network</h3>
          <span className="meta-line">
            Bivariate log-diff Granger lag-1 F-statistics over shared Observed years
          </span>
        </div>
      </div>
      {!summary || summary.edges.length === 0 ? (
        <p className="muted-note">
          Select at least two corpora with 12+ overlapping Observed years to compute directional spillovers.
        </p>
      ) : (
        <>
          <div className="table-scroll">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Source Corpus</th>
                  <th>Target Corpus</th>
                  <th>N Diff</th>
                  <th>F-stat</th>
                  <th>Delta R2</th>
                  <th>p-approx</th>
                  <th>Signal</th>
                </tr>
              </thead>
              <tbody>
                {summary.edges.map((e) => (
                  <tr key={`${e.sourceCorpus}->${e.targetCorpus}`}>
                    <td><code>{e.sourceCorpus}</code></td>
                    <td><code>{e.targetCorpus}</code></td>
                    <td>{e.nPairs}</td>
                    <td>{e.fStat.toFixed(2)}</td>
                    <td>{(e.deltaR2 * 100).toFixed(2)}%</td>
                    <td>{e.approxPValue.toExponential(2)}</td>
                    <td>{e.significant ? "Lead-Lag (p<0.05)" : "Null"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <div className="summary-strip" style={{ marginTop: "0.75rem" }}>
            {summary.netTransmitterByCorpus.map((row) => (
              <span key={row.corpus} className="status-chip">
                <strong>{row.corpus}</strong>: net={row.netFlow >= 0 ? "+" : ""}
                {row.netFlow.toFixed(2)} (out={row.outgoingAvgF.toFixed(2)}, in={row.incomingAvgF.toFixed(2)})
              </span>
            ))}
          </div>
        </>
      )}
    </section>
  );
};
