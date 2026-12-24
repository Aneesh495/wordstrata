import { summarizeByEra } from "./stats";
import type { SeriesQueryResponse } from "./types";

export function buildLatexEraTable(result: SeriesQueryResponse, lexiconSha: string): string {
  const eras = summarizeByEra(result.series);
  const esc = (s: string) => s.replace(/_/g, "\\_");
  const lines = [
    "\\begin{table}[htbp]",
    "\\centering",
    `\\caption{Era summary for \\texttt{${esc(result.canonical_term)}} in \\texttt{${esc(result.corpus)}} (SHA ${lexiconSha.slice(0, 10)})}`,
    "\\begin{tabular}{lrrrrrrr}",
    "\\toprule",
    "Era Window & Obs Yrs & Cens ($\\le 40$) & Unavail & Mean PPM & Median PPM & Trough PPM (Year) & Peak PPM (Year) \\\\",
    "\\midrule",
  ];
  for (const e of eras) {
    const mStr = e.meanPpm !== null ? e.meanPpm.toFixed(3) : "--";
    const medStr = e.medianPpm !== null ? e.medianPpm.toFixed(3) : "--";
    const trStr = e.troughPpm !== null ? `${e.troughPpm.toFixed(3)} (${e.troughYear})` : "--";
    const pkStr = e.peakPpm !== null ? `${e.peakPpm.toFixed(3)} (${e.peakYear})` : "--";
    lines.push(
      `${e.eraLabel} & ${e.observedYears} & ${e.censoredYears} & ${e.unavailableYears} & ${mStr} & ${medStr} & ${trStr} & ${pkStr} \\\\`,
    );
  }
  lines.push("\\bottomrule", "\\end{tabular}", "\\end{table}");
  return lines.join("\n");
}

export function buildReproducibleShellScript(
  term: string,
  corpora: string[],
  view: string,
  startYear: number,
  endYear: number,
): string {
  return [
    "#!/usr/bin/env bash",
    "set -euo pipefail",
    `wordstrata export --term "${term}" --corpora "${corpora.join(",")}" --view "${view}" --start-year ${startYear} --end-year ${endYear} --format csv --out "${term.replace(/\s+/g, "_")}_series.csv"`,
    `wordstrata compare-corpora --term "${term}" --corpus-a "${corpora[0] ?? "eng-us-2020"}" --corpus-b "${corpora[1] ?? "eng-gb-2020"}" --start-year ${startYear} --end-year ${endYear}`,
  ].join("\n");
}
