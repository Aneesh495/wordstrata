import React, { useMemo } from "react";
import type { SeriesQueryResponse } from "../types";

interface Props {
  seriesResult: SeriesQueryResponse | undefined;
}

const PRINT_MILESTONES: Array<{ year: number; category: string; title: string; note: string }> = [
  { year: 1806, category: "Orthography", title: "Webster Compendious Dictionary", note: "Formalizes -or / -ize / -er American conventions." },
  { year: 1828, category: "Orthography", title: "An American Dictionary of the English Language", note: "Institutionalizes US spelling separation from British norms." },
  { year: 1830, category: "Typography OCR", title: "Long-s (medial f/s) disappearance complete", note: "Pre-1835 OCR medial-s misreads sharp inflection artifact." },
  { year: 1884, category: "Lexicography", title: "Oxford English Dictionary (Fascicle I)", note: "British lexical standardization and hyphenation baseline." },
  { year: 1914, category: "Macro Shock", title: "WWI Publishing Shift (1914-1918)", note: "Abrupt technical/military print boom and humanities trough." },
  { year: 1939, category: "Macro Shock", title: "WWII Monograph Disruption (1939-1945)", note: "Paper rationing alters transatlantic corpus denominator ratios." },
  { year: 1957, category: "STEM Growth", title: "Post-Sputnik Academic Expansion", note: "Rapid genre-share surge in scientific and engineering vocabulary." },
  { year: 1995, category: "Technology", title: "Commercial Web & Computing Boom", note: "Exponential neologism emergence in computing & media registers." },
];

export const CorpusTimelineModal: React.FC<Props> = ({ seriesResult }) => {
  const peakYr = seriesResult?.summary.peak_year ?? null;

  const rankedEvents = useMemo(() => {
    return PRINT_MILESTONES.map((ev) => ({
      ...ev,
      dist: peakYr !== null ? Math.abs(ev.year - peakYr) : 999,
    })).sort((a, b) => a.dist - b.dist);
  }, [peakYr]);

  return (
    <section className="panel-card" aria-label="Historical print timeline and peak alignment">
      <div className="card-header">
        <div>
          <h3>Print-History Milestone Context {peakYr ? `(Peak=${peakYr})` : ""}</h3>
          <p className="meta-line">
            Aligns observed trajectory peaks against documented typography, orthographic reform, and genre-denominator regimes.
          </p>
        </div>
      </div>

      <div className="table-scroll">
        <table className="data-table">
          <thead>
            <tr>
              <th>Year</th>
              <th>Regime</th>
              <th>Milestone</th>
              <th>Corpus Impact</th>
            </tr>
          </thead>
          <tbody>
            {rankedEvents.slice(0, 6).map((ev) => (
              <tr key={ev.title}>
                <td><strong>{ev.year}</strong></td>
                <td><span className="badge">{ev.category}</span></td>
                <td>{ev.title}</td>
                <td>{ev.note}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  );
};
