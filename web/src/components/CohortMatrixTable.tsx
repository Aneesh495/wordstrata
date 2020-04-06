import React, { useEffect, useState } from "react";
import { api } from "../api";
import type { CorpusId, SeriesQueryResponse } from "../types";

interface Props {
  corpus: CorpusId;
  startYear: number;
  endYear: number;
  onSelectTerm: (t: string) => void;
}

const BENCHMARK_COHORT = [
  "color",
  "colour",
  "program",
  "programme",
  "freedom",
  "science",
  "algorithm",
  "epidemic",
];

export const CohortMatrixTable: React.FC<Props> = ({
  corpus,
  startYear,
  endYear,
  onSelectTerm,
}) => {
  const [rows, setRows] = useState<SeriesQueryResponse[]>([]);
  const [elapsedUs, setElapsedUs] = useState(0);

  useEffect(() => {
    let cancelled = false;
    api
      .batch(
        BENCHMARK_COHORT.map((term) => ({
          term,
          corpus,
          view: "case_folded_surface",
          start_year: startYear,
          end_year: endYear,
        })),
      )
      .then((res) => {
        if (!cancelled) {
          setRows(res.items);
          setElapsedUs(res.total_elapsed_micros);
        }
      })
      .catch(() => {});
    return () => {
      cancelled = true;
    };
  }, [corpus, startYear, endYear]);

  return (
    <section className="panel-card" aria-label="Multi-term Rust batch cohort summary table">
      <div className="card-header">
        <div>
          <h3>Batch Anchor Cohort Benchmark (<code>{corpus}</code>)</h3>
          <p className="meta-line">
            Single <code>POST /api/v1/batch</code> query across 8 contrast lexemes ({(elapsedUs / 1000).toFixed(2)} ms total engine time).
          </p>
        </div>
      </div>

      <div className="table-scroll">
        <table className="data-table">
          <thead>
            <tr>
              <th>Term</th>
              <th>Category</th>
              <th>Observed Yrs</th>
              <th>Censored Yrs</th>
              <th>Mean PPM</th>
              <th>Peak (Yr)</th>
              <th>Total Matches</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((r) => (
              <tr key={r.query}>
                <td>
                  <button type="button" className="chip-btn" onClick={() => onSelectTerm(r.query)}>
                    {r.query}
                  </button>
                </td>
                <td><code>{r.category}</code></td>
                <td>{r.summary.observed_years}</td>
                <td>{r.summary.censored_years}</td>
                <td>{r.summary.mean_observed_ppm !== null ? r.summary.mean_observed_ppm.toFixed(3) : "none"}</td>
                <td>{r.summary.peak_ppm !== null ? `${r.summary.peak_ppm.toFixed(3)} (${r.summary.peak_year})` : "none"}</td>
                <td>{r.summary.total_match_count.toLocaleString()}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  );
};
