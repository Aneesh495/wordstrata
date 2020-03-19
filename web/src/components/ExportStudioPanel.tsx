import React, { useMemo, useState } from "react";
import { buildLatexEraTable, buildReproducibleShellScript } from "../latex_export";
import type { CorpusId, MultiCorpusSeriesResult } from "../types";

interface Props {
  queryData: MultiCorpusSeriesResult | null;
  lexiconSha: string;
  selectedCorpora: CorpusId[];
  view: string;
  startYear: number;
  endYear: number;
}

export const ExportStudioPanel: React.FC<Props> = ({
  queryData,
  lexiconSha,
  selectedCorpora,
  view,
  startYear,
  endYear,
}) => {
  const [formatTab, setFormatTab] = useState<"latex" | "bash">("latex");
  const primary = queryData?.results[0];

  const latexSnippet = useMemo(
    () => (primary ? buildLatexEraTable(primary, lexiconSha) : "% Query a series to generate LaTeX table"),
    [primary, lexiconSha],
  );
  const bashSnippet = useMemo(
    () =>
      buildReproducibleShellScript(
        queryData?.term ?? "colour",
        selectedCorpora,
        view,
        startYear,
        endYear,
      ),
    [queryData?.term, selectedCorpora, view, startYear, endYear],
  );

  return (
    <section className="panel-card" aria-label="Publication export and CLI reproduction studio">
      <div className="card-header">
        <div>
          <h3>Reproducible Export Studio (LaTeX Booktabs &amp; CLI Script)</h3>
          <p className="meta-line">
            Deterministic publication snippets stamped with Lexicon SHA-256 <code>{lexiconSha.slice(0, 12)}</code>.
          </p>
        </div>
        <div className="export-actions">
          <button
            type="button"
            className={formatTab === "latex" ? "primary-btn" : "secondary-btn"}
            onClick={() => setFormatTab("latex")}
          >
            LaTeX Table
          </button>
          <button
            type="button"
            className={formatTab === "bash" ? "primary-btn" : "secondary-btn"}
            onClick={() => setFormatTab("bash")}
          >
            CLI Script
          </button>
        </div>
      </div>

      <pre className="cli-box" style={{ whiteSpace: "pre-wrap" }}>
        {formatTab === "latex" ? latexSnippet : bashSnippet}
      </pre>
    </section>
  );
};
