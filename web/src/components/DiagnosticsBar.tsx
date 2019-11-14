import React, { useEffect, useState } from "react";
import { totalQueryLatencyMicros } from "../stats";
import type { CorpusInfo, MultiCorpusSeriesResult } from "../types";

interface Props {
  queryData: MultiCorpusSeriesResult | null;
  corporaList: CorpusInfo[];
  onStepYearWindow?: (delta: number) => void;
}

export const DiagnosticsBar: React.FC<Props> = ({ queryData, corporaList, onStepYearWindow }) => {
  const [showHelp, setShowHelp] = useState(false);

  useEffect(() => {
    const onKey = (ev: KeyboardEvent) => {
      const target = ev.target as HTMLElement | null;
      if (target && (target.tagName === "INPUT" || target.tagName === "TEXTAREA" || target.tagName === "SELECT")) {
        return;
      }
      if (ev.key === "?") {
        setShowHelp((v) => !v);
      } else if (ev.key === "Escape") {
        setShowHelp(false);
      } else if (ev.key === "[" && onStepYearWindow) {
        onStepYearWindow(-20);
      } else if (ev.key === "]" && onStepYearWindow) {
        onStepYearWindow(20);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onStepYearWindow]);

  const totalSeriesCount = corporaList.reduce((acc, c) => acc + c.total_distinct_series, 0);
  const totalObsCount = corporaList.reduce((acc, c) => acc + c.total_observations, 0);
  const queryResults = queryData?.results ?? [];
  const totalLatencyUs = totalQueryLatencyMicros(queryResults);
  const cacheHits = queryResults.reduce((acc, r) => acc + r.cost.cache_hits, 0);
  const cacheMisses = queryResults.reduce((acc, r) => acc + r.cost.cache_misses, 0);
  const diskBytes = queryResults.reduce((acc, r) => acc + r.cost.disk_bytes_read, 0);

  return (
    <footer className="diagnostics-footer" aria-label="Engine performance and observability telemetry">
      <div className="diag-chips">
        <span className="diag-chip">Indexed Series: {totalSeriesCount.toLocaleString()}</span>
        <span className="diag-chip">Annual Observations: {totalObsCount.toLocaleString()}</span>
        {queryResults.length > 0 && (
          <>
            <span className="diag-chip">Last Query: {(totalLatencyUs / 1000).toFixed(2)} ms</span>
            <span className="diag-chip">Cache Hits/Misses: {cacheHits}/{cacheMisses}</span>
            <span className="diag-chip">Disk Read: {(diskBytes / 1024).toFixed(1)} KiB</span>
          </>
        )}
      </div>

      <div className="diag-actions">
        <button type="button" className="chip-btn" onClick={() => setShowHelp((v) => !v)}>
          Observability &amp; Shortcuts (?)
        </button>
      </div>

      {showHelp && (
        <div className="help-modal-backdrop" role="dialog" aria-modal="true" aria-label="Wordstrata Observability Legend">
          <div className="help-modal">
            <div className="card-header">
              <h3>Observability States &amp; Shortcuts</h3>
              <button type="button" className="secondary-btn" onClick={() => setShowHelp(false)}>
                Close (Esc)
              </button>
            </div>
            <ul className="help-list">
              <li>
                <strong>Observed</strong>: Exact match and volume counts reported directly from partitioned indices.
              </li>
              <li>
                <strong>CensoredBelowThreshold</strong>: Shaded amber band for Google Books Ngram v3 years at or below the 40-match publication floor (modeled as interval likelihood, never zero).
              </li>
              <li>
                <strong>Unavailable</strong>: Hatched gap when a year falls outside a corpus span or an uningested shard order.
              </li>
              <li>
                <strong>MeasurableZero</strong>: Verified zero occurrences across raw self-indexed corpora (Inaugural, State of the Union, Brown, OpenAlex).
              </li>
              <li>
                <strong>Shortcuts</strong>: Press <code>[</code> or <code>]</code> to shift window bounds by 20 years, <code>?</code> to toggle this guide.
              </li>
            </ul>
          </div>
        </div>
      )}
    </footer>
  );
};
