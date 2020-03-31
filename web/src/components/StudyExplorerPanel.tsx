import React, { useEffect, useState } from "react";
import { api } from "../api";
import { StudyComparisonMatrix } from "./StudyComparisonMatrix";

interface HypothesisRow {
  hid: string;
  title: string;
  effect_size: number;
  p_value_fdr: number;
  conclusion: string;
}

interface AblationRow {
  name: string;
  param_l2_delta: number;
  evaluations?: {
    temporal_holdout?: { auroc: number; ece_calibrated: number; brier_calibrated: number };
    family_holdout?: { auroc: number };
  };
}

export const StudyExplorerPanel: React.FC = () => {
  const [bundle, setBundle] = useState<Record<string, unknown> | null>(null);
  const [tab, setTab] = useState<"hypotheses" | "ablations" | "changepoints">("hypotheses");

  useEffect(() => {
    api.studies().then((d) => setBundle(d as Record<string, unknown>)).catch(() => {});
  }, []);

  const hyps = (bundle?.hypotheses_fdr as HypothesisRow[] | undefined) ?? [];
  const seq = (bundle?.sequence_learning as { ablations?: AblationRow[] } | undefined) ?? {};
  const ablations = seq.ablations ?? [];
  const cps = (bundle?.changepoints as Array<{
    term: string;
    corpus: string;
    change_points: number[];
    delta_bic: number;
    is_significant: boolean;
  }> | undefined) ?? [];

  return (
    <div className="panel-card">
      <div className="card-header">
        <h3>Empirical Study &amp; Sequence Ablation Evidence</h3>
        <div className="export-actions">
          <button type="button" className="chip-btn" onClick={() => setTab("hypotheses")}>
            BH-FDR Hypotheses ({hyps.length})
          </button>
          <button type="button" className="chip-btn" onClick={() => setTab("ablations")}>
            Sequence Ablations ({ablations.length})
          </button>
          <button type="button" className="chip-btn" onClick={() => setTab("changepoints")}>
            BIC Change-Points ({cps.length})
          </button>
        </div>
      </div>

      {hyps.length === 0 && ablations.length === 0 && (
        <p className="meta-line">
          No frozen study summary loaded yet. Run <code>make study</code> or{" "}
          <code>make acceptance</code> to populate live empirical tables.
        </p>
      )}

      {tab === "hypotheses" && hyps.length > 0 && (
        <div className="heatmap-scroll">
          <table className="heatmap-table">
            <thead>
              <tr>
                <th>ID</th>
                <th>Hypothesis</th>
                <th>Effect</th>
                <th>FDR q-val</th>
                <th>Conclusion</th>
              </tr>
            </thead>
            <tbody>
              {hyps.map((h) => (
                <tr key={h.hid}>
                  <td><strong>{h.hid}</strong></td>
                  <td style={{ textAlign: "left" }}>{h.title}</td>
                  <td>{h.effect_size.toFixed(4)}</td>
                  <td>{h.p_value_fdr.toFixed(4)}</td>
                  <td><code>{h.conclusion}</code></td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      {tab === "ablations" && ablations.length > 0 && (
        <div className="heatmap-scroll">
          <table className="heatmap-table">
            <thead>
              <tr>
                <th>Config</th>
                <th>Param L2 Delta</th>
                <th>Temporal AUROC</th>
                <th>Calibrated ECE</th>
                <th>Family Holdout AUROC</th>
              </tr>
            </thead>
            <tbody>
              {ablations.map((a) => (
                <tr key={a.name}>
                  <td style={{ textAlign: "left" }}><strong>{a.name}</strong></td>
                  <td>{a.param_l2_delta.toFixed(2)}</td>
                  <td>{a.evaluations?.temporal_holdout?.auroc?.toFixed(3) ?? "n/a"}</td>
                  <td>{a.evaluations?.temporal_holdout?.ece_calibrated?.toFixed(3) ?? "n/a"}</td>
                  <td>{a.evaluations?.family_holdout?.auroc?.toFixed(3) ?? "n/a"}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      {tab === "changepoints" && cps.length > 0 && (
        <div className="heatmap-scroll">
          <table className="heatmap-table">
            <thead>
              <tr>
                <th>Term</th>
                <th>Corpus</th>
                <th>Detected Break Years</th>
                <th>Delta BIC</th>
                <th>Significant</th>
              </tr>
            </thead>
            <tbody>
              {cps.slice(0, 15).map((c, idx) => (
                <tr key={idx}>
                  <td><strong>{c.term}</strong></td>
                  <td>{c.corpus}</td>
                  <td>{c.change_points.join(", ") || "none"}</td>
                  <td>{c.delta_bic.toFixed(1)}</td>
                  <td>{String(c.is_significant)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      {hyps.length > 0 && (
        <StudyComparisonMatrix
          studies={ablations.slice(0, 6).map((a, i) => ({
            study_id: `AB-${i + 1}`,
            title: a.name,
            primary_metric_name: "temporal_auroc",
            primary_metric_value: a.evaluations?.temporal_holdout?.auroc ?? 0,
          }))}
          hypotheses={hyps.map((h) => ({
            hypothesis_id: h.hid,
            description: h.title,
            test_name: "BH-FDR",
            fdr_q_value: h.p_value_fdr,
            p_value: h.p_value_fdr,
            rejected_fdr_05: h.p_value_fdr < 0.05,
          }))}
          forestItems={hyps
            .filter((h) => Number.isFinite(h.effect_size))
            .map((h) => ({
              label: h.hid,
              estimate: h.effect_size,
              standardError: Math.max(0.05, Math.abs(h.effect_size) * 0.2),
            }))}
        />
      )}
    </div>
  );
};
