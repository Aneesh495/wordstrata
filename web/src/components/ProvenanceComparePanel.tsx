import React from "react";
import { buildBibtexCitation, computeRatioBetweenSeries } from "../dsl_validator";
import type { MultiCorpusSeriesResult } from "../types";

interface Props {
  queryData: MultiCorpusSeriesResult | null;
  lexiconSha: string;
}

export const ProvenanceComparePanel: React.FC<Props> = ({ queryData, lexiconSha }) => {
  if (!queryData || queryData.results.length < 2) {
    return null;
  }

  const first = queryData.results[0];
  const second = queryData.results[1];
  const ratios = computeRatioBetweenSeries(first, second).filter((r) => r.state === "observed" && r.ratio !== null);
  const logRatios = ratios.map((r) => Math.log2(Math.max(r.ratio!, 1e-9)));
  const medianLog2 =
    logRatios.length > 0
      ? [...logRatios].sort((a, b) => a - b)[Math.floor(logRatios.length / 2)]
      : null;

  const bibtex = buildBibtexCitation(queryData.term, first.corpus, lexiconSha);

  return (
    <section className="panel-card" aria-label="Cross-corpus ratio and reproducible provenance">
      <div className="card-header">
        <div>
          <h3>
            Cross-Corpus Log-Ratio &amp; Citation Card (<code>{first.corpus}</code> vs <code>{second.corpus}</code>)
          </h3>
          <p className="meta-line">
            Paired observed overlap: {ratios.length} years | Median log2 ratio:{" "}
            {medianLog2 !== null ? `${medianLog2 >= 0 ? "+" : ""}${medianLog2.toFixed(3)}` : "n/a"} (strictly suppressed where either side is Censored or Unavailable)
          </p>
        </div>
      </div>
      <pre className="cli-box" style={{ whiteSpace: "pre-wrap" }}>{bibtex}</pre>
    </section>
  );
};
