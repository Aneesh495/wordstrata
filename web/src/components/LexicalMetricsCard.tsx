import React, { useMemo } from "react";
import { computeTemporalConcentration } from "../register_calc";
import type { MultiCorpusSeriesResult } from "../types";

interface Props {
  queryData: MultiCorpusSeriesResult | null;
}

export const LexicalMetricsCard: React.FC<Props> = ({ queryData }) => {
  const rows = useMemo(() => {
    if (!queryData) return [];
    return queryData.results.map(computeTemporalConcentration);
  }, [queryData]);

  if (rows.length === 0) return null;

  return (
    <section className="panel-card">
      <div className="card-header">
        <div>
          <h3>Temporal Dispersion &amp; Gini Concentration</h3>
          <span className="meta-line">
            Uniform usage approaches Gini = 0; single-decade spikes approach 1.0
          </span>
        </div>
      </div>
      <div className="table-scroll">
        <table className="data-table">
          <thead>
            <tr>
              <th>Corpus</th>
              <th>Observed Yrs</th>
              <th>Mean PPM</th>
              <th>Gini Index</th>
              <th>Herfindahl HHI</th>
              <th>CV (SD/Mean)</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((r) => (
              <tr key={r.corpus}>
                <td><code>{r.corpus}</code></td>
                <td>{r.observedCount}</td>
                <td>{r.meanPpm.toFixed(3)}</td>
                <td>{r.giniConcentration.toFixed(3)}</td>
                <td>{r.herfindahlHhi.toFixed(4)}</td>
                <td>{r.coefficientOfVariation.toFixed(2)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  );
};
