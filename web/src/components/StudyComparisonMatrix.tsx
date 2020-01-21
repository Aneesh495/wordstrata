import React, { useMemo, useState } from "react";
import { computeRandomEffectsPool, type ForestItem } from "../meta_calc";

interface StudyRow {
  study_id: string;
  title: string;
  primary_metric_name: string;
  primary_metric_value: number | string;
}

interface HypothesisRow {
  hypothesis_id: string;
  description: string;
  test_name?: string;
  fdr_q_value?: number;
  p_value?: number;
  rejected_fdr_05?: boolean;
}

interface Props {
  studies: StudyRow[];
  hypotheses: HypothesisRow[];
  forestItems?: ForestItem[];
}

export const StudyComparisonMatrix: React.FC<Props> = ({
  studies,
  hypotheses,
  forestItems = [],
}) => {
  const [onlySignificant, setOnlySignificant] = useState(false);
  const [filterText, setFilterText] = useState("");

  const filteredHyps = useMemo(() => {
    const q = filterText.trim().toLowerCase();
    return hypotheses.filter((h) => {
      if (onlySignificant && !h.rejected_fdr_05) return false;
      if (!q) return true;
      return (
        h.hypothesis_id.toLowerCase().includes(q) ||
        h.description.toLowerCase().includes(q) ||
        (h.test_name ?? "").toLowerCase().includes(q)
      );
    });
  }, [hypotheses, onlySignificant, filterText]);

  const meta = useMemo(() => computeRandomEffectsPool(forestItems), [forestItems]);

  return (
    <section className="panel-card" aria-label="Cross-study quantitative hypothesis and meta-analysis matrix">
      <div className="card-header">
        <div>
          <h3>Preregistered Hypothesis &amp; Random-Effects Registry ({studies.length} Studies)</h3>
          <p className="meta-line">
            BH-FDR controlled claim ledger with optional DerSimonian-Laird heterogeneity pooling.
          </p>
        </div>
        <div className="export-actions">
          <input
            type="text"
            value={filterText}
            onChange={(e) => setFilterText(e.target.value)}
            placeholder="Filter hypothesis..."
            aria-label="Filter hypotheses"
          />
          <label className="legend-chip">
            <input
              type="checkbox"
              checked={onlySignificant}
              onChange={(e) => setOnlySignificant(e.target.checked)}
            />
            <span>FDR &lt; 0.05 only</span>
          </label>
        </div>
      </div>

      {meta && (
        <div className="hover-readout">
          <strong>Random-Effects Pool:</strong> {meta.pooledEstimate} (95% CI [{meta.ciLow}, {meta.ciHigh}]) |{" "}
          I^2 = {meta.iSquaredPct}% | tau^2 = {meta.tau2} | Cochran Q = {meta.cochranQ}
        </div>
      )}

      <div className="table-scroll">
        <table className="data-table">
          <thead>
            <tr>
              <th>ID</th>
              <th>Hypothesis</th>
              <th>Test</th>
              <th>q-value</th>
              <th>Status</th>
            </tr>
          </thead>
          <tbody>
            {filteredHyps.map((h) => {
              const qv = h.fdr_q_value ?? h.p_value ?? 1;
              return (
                <tr key={h.hypothesis_id}>
                  <td><code>{h.hypothesis_id}</code></td>
                  <td>{h.description}</td>
                  <td>{h.test_name ?? "NB2-offset"}</td>
                  <td>{Number(qv).toExponential(2)}</td>
                  <td>
                    <span className="badge">
                      {h.rejected_fdr_05 ? "Rejected Null (FDR<0.05)" : "Null / Indeterminate"}
                    </span>
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </section>
  );
};
