import React, { useEffect, useState } from "react";
import { api } from "../api";
import type { CorpusCompareResponse, CorpusId } from "../types";

interface Props {
  term: string;
  corpusA: CorpusId;
  corpusB: CorpusId;
  startYear: number;
  endYear: number;
}

export const CorpusComparatorPanel: React.FC<Props> = ({
  term,
  corpusA,
  corpusB,
  startYear,
  endYear,
}) => {
  const [data, setData] = useState<CorpusCompareResponse | null>(null);
  const [err, setErr] = useState<string | null>(null);

  useEffect(() => {
    if (!term.trim() || corpusA === corpusB) {
      setData(null);
      return;
    }
    let cancelled = false;
    api
      .compare(term.trim(), corpusA, corpusB, startYear, endYear)
      .then((res) => {
        if (!cancelled) {
          setData(res);
          setErr(null);
        }
      })
      .catch((e) => {
        if (!cancelled) setErr(String(e));
      });
    return () => {
      cancelled = true;
    };
  }, [term, corpusA, corpusB, startYear, endYear]);

  if (corpusA === corpusB) {
    return (
      <section className="panel-card" aria-label="Cross-corpus statistical comparator">
        <h3>Native Rust Cross-Corpus Concordance &amp; Dunning G^2</h3>
        <p className="meta-line">Select at least two distinct corpora above to compute Dunning G^2, Lin CCC, and JSD concordance.</p>
      </section>
    );
  }

  return (
    <section className="panel-card" aria-label="Cross-corpus statistical comparator">
      <div className="card-header">
        <div>
          <h3>
            Concordance &amp; Log-Odds Audit (<code>{corpusA}</code> vs <code>{corpusB}</code>)
          </h3>
          <p className="meta-line">
            Native Rust <code>/api/v1/compare</code> evaluation across shared observed years without censoring zero-fill.
          </p>
        </div>
      </div>

      {err && <div className="alert-error">{err}</div>}
      {data && data.alignment.overlaps_corpora_flag && (
        <div className="alert-warn">
          Overlap Hazard: {corpusA} and {corpusB} share underlying printed works; cross-corpus SE treats dependence conservatively.
        </div>
      )}

      {data && (
        <div className="table-scroll">
          <table className="data-table">
            <thead>
              <tr>
                <th>Metric</th>
                <th>Value</th>
                <th>Interpretation</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td>Joint Observed Years / Both Censored</td>
                <td>{data.alignment.joint_observed_years} obs / {data.alignment.both_censored_years} cens</td>
                <td>Discordant censored years: {data.alignment.discordant_censor_years}</td>
              </tr>
              <tr>
                <td>Lin Concordance Correlation (CCC)</td>
                <td>{data.alignment.lins_concordance_ccc.toFixed(4)}</td>
                <td>First-diff Pearson r: {data.alignment.pearson_r_diff_log1p.toFixed(4)}</td>
              </tr>
              <tr>
                <td>Jensen-Shannon Divergence</td>
                <td>{data.alignment.jensen_shannon_bits.toFixed(5)} bits</td>
                <td>Mean |diff|: {data.alignment.mean_abs_ppm_diff.toFixed(3)} ppm</td>
              </tr>
              {data.dunning_g2 && (
                <tr>
                  <td>Dunning G^2 / Log-Odds (A vs B)</td>
                  <td>G^2 = {data.dunning_g2.dunning_g2.toFixed(1)}</td>
                  <td>
                    logOR = {data.dunning_g2.log_odds_ratio.toFixed(3)} (+/- {data.dunning_g2.se_log_odds.toFixed(4)}) |{" "}
                    {data.dunning_g2.ppm_a.toFixed(2)} vs {data.dunning_g2.ppm_b.toFixed(2)} ppm
                  </td>
                </tr>
              )}
              <tr>
                <td>Longest Active Spell (&ge;0.5 ppm in {corpusA})</td>
                <td>{data.survival_a_longest_spell} yrs</td>
                <td>
                  Theil-Sen slope: {data.smoothing_a.theil_sen_ppm_per_decade !== null ? `${data.smoothing_a.theil_sen_ppm_per_decade.toFixed(4)} ppm/dec` : "n/a"}
                </td>
              </tr>
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
};
