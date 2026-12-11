import React, { useEffect, useState } from "react";
import { api } from "./api";
import { AnomalyAuditPanel } from "./components/AnomalyAuditPanel";
import { CausalItsPanel } from "./components/CausalItsPanel";
import { CausalLagPanel } from "./components/CausalLagPanel";
import { ChangepointBenchPanel } from "./components/ChangepointBenchPanel";
import { CohortMatrixTable } from "./components/CohortMatrixTable";
import { CohortSurvivalPanel } from "./components/CohortSurvivalPanel";
import { CompositionLabPanel } from "./components/CompositionLabPanel";
import { CorpusAuditPanel } from "./components/CorpusAuditPanel";
import { CorpusComparatorPanel } from "./components/CorpusComparatorPanel";
import { CorpusHealthBar } from "./components/CorpusHealthBar";
import { CorpusTimelineModal } from "./components/CorpusTimelineModal";
import { DenominatorAuditPanel } from "./components/DenominatorAuditPanel";
import { DiagnosticsBar } from "./components/DiagnosticsBar";
import { EventStudyPanel } from "./components/EventStudyPanel";
import { ExportStudioPanel } from "./components/ExportStudioPanel";
import { ForecastWorkbenchPanel } from "./components/ForecastWorkbenchPanel";
import { InflectionFamilyPanel } from "./components/InflectionFamilyPanel";
import { LexicalMetricsCard } from "./components/LexicalMetricsCard";
import { LexicalWavePanel } from "./components/LexicalWavePanel";
import { MissingnessHeatmap } from "./components/MissingnessHeatmap";
import { OcrLatticePanel } from "./components/OcrLatticePanel";
import { PhoneticVariantsPanel } from "./components/PhoneticVariantsPanel";
import { PosComparisonPanel } from "./components/PosComparisonPanel";
import { PosDriftPanel } from "./components/PosDriftPanel";
import { ProvenanceComparePanel } from "./components/ProvenanceComparePanel";
import { SmallMultiplesPanel } from "./components/SmallMultiplesPanel";
import { SpellingNetworkPanel } from "./components/SpellingNetworkPanel";
import { SpilloverNetworkPanel } from "./components/SpilloverNetworkPanel";
import { StudyExplorerPanel } from "./components/StudyExplorerPanel";
import { SurvivalCurvePanel } from "./components/SurvivalCurvePanel";
import { TimeSeriesChart } from "./components/TimeSeriesChart";
import { TurnoverRboPanel } from "./components/TurnoverRboPanel";
import { WildcardExplorerPanel } from "./components/WildcardExplorerPanel";
import { ZipfAndCategoryPanel } from "./components/ZipfAndCategoryPanel";
import { ZipfMandelbrotPanel } from "./components/ZipfMandelbrotPanel";
import { buildProvenanceCsv } from "./decimate";
import type {
  CategoryYearMass,
  CorpusId,
  CorpusInfo,
  DenominatorRow,
  HealthResponse,
  LexiconSearchHit,
  MetricMode,
  MultiCorpusSeriesResult,
  VariantPair,
  ZipfRankEntry,
} from "./types";

const GUIDED_EXAMPLES = [
  { label: "Spelling Pair (colour)", term: "colour", view: "orthography", corpora: ["eng-us-2020", "eng-gb-2020"] as CorpusId[] },
  { label: "OCR Medial-s (beft)", term: "beft", view: "case_folded", corpora: ["eng-2020", "eng-gb-2020"] as CorpusId[] },
  { label: "Multiword (nursery school)", term: "nursery school", view: "phrase", corpora: ["eng-gb-2020", "eng-us-2020"] as CorpusId[] },
  { label: "Hyphenated (well-being)", term: "well-being", view: "case_folded", corpora: ["eng-us-2020", "eng-gb-2020", "openalex-en"] as CorpusId[] },
  { label: "Cross-Corpus (epidemic)", term: "epidemic", view: "case_folded", corpora: ["eng-2020", "openalex-en", "us-state-union"] as CorpusId[] },
  { label: "Out-of-Lexicon (qzjxkw)", term: "qzjxkw", view: "case_folded", corpora: ["eng-us-2020", "eng-gb-2020"] as CorpusId[] },
];

export const App: React.FC = () => {
  const params = new URLSearchParams(window.location.search);

  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [corporaList, setCorporaList] = useState<CorpusInfo[]>([]);
  const [term, setTerm] = useState(params.get("term") ?? "colour");
  const [searchInput, setSearchInput] = useState(params.get("term") ?? "colour");
  const [selectedCorpora, setSelectedCorpora] = useState<CorpusId[]>(
    (params.get("corpora")?.split(",") as CorpusId[]) ?? ["eng-us-2020", "eng-gb-2020"],
  );
  const [view, setView] = useState(params.get("view") ?? "case_folded");
  const [startYear, setStartYear] = useState(Number(params.get("start") ?? 1800));
  const [endYear, setEndYear] = useState(Number(params.get("end") ?? 2019));
  const [mode, setMode] = useState<MetricMode>((params.get("mode") as MetricMode) ?? "ppm");
  const [smooth, setSmooth] = useState(Number(params.get("smooth") ?? 1));
  const [showEvents, setShowEvents] = useState(true);
  const [showChangePoints, setShowChangePoints] = useState(true);

  const [queryData, setQueryData] = useState<MultiCorpusSeriesResult | null>(null);
  const [lexiconSha, setLexiconSha] = useState("");
  const [searchHits, setSearchHits] = useState<LexiconSearchHit[]>([]);
  const [searchMode, setSearchMode] = useState<"prefix" | "fuzzy">("prefix");
  const [variants, setVariants] = useState<VariantPair[]>([]);
  const [zipf, setZipf] = useState<ZipfRankEntry[]>([]);
  const [categories, setCategories] = useState<Record<string, Record<string, CategoryYearMass>>>({});
  const [denomRows, setDenomRows] = useState<DenominatorRow[]>([]);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    api.health().then(setHealth).catch((e) => setErrorMsg(String(e)));
    api
      .corpora()
      .then((res) => {
        setCorporaList(res.corpora);
      })
      .catch((e) => setErrorMsg(String(e)));
  }, []);

  useEffect(() => {
    const u = new URLSearchParams();
    u.set("term", term);
    u.set("corpora", selectedCorpora.join(","));
    u.set("view", view);
    u.set("start", String(startYear));
    u.set("end", String(endYear));
    u.set("mode", mode);
    u.set("smooth", String(smooth));
    window.history.replaceState(null, "", `?${u.toString()}`);
  }, [term, selectedCorpora, view, startYear, endYear, mode, smooth]);

  useEffect(() => {
    if (!term.trim() || selectedCorpora.length === 0) return;
    const request = new AbortController();
    const { signal } = request;
    setLoading(true);
    setErrorMsg(null);
    setQueryData(null);
    setLexiconSha("");
    setVariants([]);
    Promise.all([
      api.querySeries(term, selectedCorpora, view, startYear, endYear, signal),
      api.variants(term, signal),
    ])
      .then(([qRes, vRes]) => {
        if (signal.aborted) return;
        setQueryData(qRes.data);
        setLexiconSha(qRes.lexicon_sha256);
        setVariants(vRes.variant_pairs);
      })
      .catch((e) => { if (!signal.aborted) setErrorMsg(String(e)); })
      .finally(() => { if (!signal.aborted) setLoading(false); });
    return () => request.abort();
  }, [term, selectedCorpora, view, startYear, endYear]);

  const primaryCorpus = selectedCorpora[0] ?? "eng-us-2020";
  const secondaryCorpus = selectedCorpora[1] ?? (primaryCorpus === "eng-gb-2020" ? "eng-us-2020" : "eng-gb-2020");
  useEffect(() => {
    if (corporaList.length === 0) return;
    const active = corporaList.some((c) => c.corpus_id === primaryCorpus)
      ? primaryCorpus
      : corporaList[0].corpus_id;
    api.zipf(active, 150).then((r) => setZipf(r.rows)).catch(() => {});
    api.categories(active).then((r) => setCategories(r.category_annual_mass)).catch(() => {});
    api.denominators(active).then((r) => setDenomRows(r.rows)).catch(() => {});
  }, [primaryCorpus, corporaList]);

  useEffect(() => {
    const q = searchInput.trim();
    if (q.length < 2) {
      setSearchHits([]);
      return;
    }
    const timer = setTimeout(() => {
      api
        .searchLexicon(q, searchMode, 12)
        .then((r) => setSearchHits(r.results))
        .catch(() => setSearchHits([]));
    }, 150);
    return () => clearTimeout(timer);
  }, [searchInput, searchMode]);

  const toggleCorpus = (cid: CorpusId) => {
    setSelectedCorpora((prev) => {
      if (prev.includes(cid)) {
        return prev.length > 1 ? prev.filter((x) => x !== cid) : prev;
      }
      return [...prev, cid];
    });
  };

  const downloadBlob = (content: string, filename: string, mime: string) => {
    const blob = new Blob([content], { type: mime });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    a.click();
    URL.revokeObjectURL(url);
  };

  const cliCommand = `wordstrata export --term "${term}" --corpora "${selectedCorpora.join(",")}" --view "${view}" --start-year ${startYear} --end-year ${endYear} --format csv --out export_${term.replace(/\s+/g, "_")}.csv`;

  return (
    <div className="app-shell">
      <header className="top-bar">
        <div>
          <h1>Wordstrata Lexical Atlas</h1>
          <p className="subtitle">
            Historical English word frequencies, denominator audits, censoring bounds, and cross-corpus validation
          </p>
        </div>
        {health && (
          <div className="status-pill">
            <span>Lexicon: {health.lexicon_entries.toLocaleString()} entries</span>
            <span>Corpora: {health.corpora_count}</span>
            <span>SHA: {health.lexicon_sha256.slice(0, 10)}</span>
          </div>
        )}
      </header>

      <section className="controls-panel">
        <form
          className="search-row"
          onSubmit={(e) => {
            e.preventDefault();
            if (searchInput.trim()) setTerm(searchInput.trim());
          }}
        >
          <label htmlFor="term-input" className="sr-only">
            Lexical term or phrase
          </label>
          <input
            id="term-input"
            type="text"
            value={searchInput}
            onChange={(e) => setSearchInput(e.target.value)}
            placeholder="Query word, spelling variant, or 2-gram phrase..."
            className="term-input"
          />
          <select
            aria-label="Autocomplete mode"
            value={searchMode}
            onChange={(e) => setSearchMode(e.target.value as "prefix" | "fuzzy")}
          >
            <option value="prefix">Trie Prefix</option>
            <option value="fuzzy">Trie Fuzzy (d&le;1)</option>
          </select>
          <button type="submit" className="primary-btn">
            Analyze Series
          </button>
        </form>

        {searchHits.length > 0 && searchInput !== term && (
          <div className="autocomplete-strip" role="listbox" aria-label="Lexicon suggestions">
            {searchHits.map((h) => (
              <button
                key={h.term}
                type="button"
                className="chip-btn"
                onClick={() => {
                  setSearchInput(h.term);
                  setTerm(h.term);
                  setSearchHits([]);
                }}
              >
                {h.term} <small>({h.category})</small>
              </button>
            ))}
          </div>
        )}

        <div className="guided-row">
          <span className="row-label">Guided examples:</span>
          {GUIDED_EXAMPLES.map((ex) => (
            <button
              key={ex.label}
              type="button"
              className="chip-btn"
              onClick={() => {
                setSearchInput(ex.term);
                setTerm(ex.term);
                setView(ex.view);
                setSelectedCorpora(ex.corpora);
              }}
            >
              {ex.label}
            </button>
          ))}
        </div>

        <div className="filters-row">
          <div className="filter-group">
            <span className="row-label">Corpora:</span>
            {corporaList.map((c) => (
              <label key={c.corpus_id} className="check-pill">
                <input
                  type="checkbox"
                  checked={selectedCorpora.includes(c.corpus_id)}
                  onChange={() => toggleCorpus(c.corpus_id)}
                />
                {c.corpus_id}
              </label>
            ))}
          </div>

          <div className="filter-group">
            <label>
              View:
              <select value={view} onChange={(e) => setView(e.target.value)}>
                <option value="case_folded">Case-folded surface</option>
                <option value="strict">Strict surface</option>
                <option value="inflection">Inflection family</option>
                <option value="orthography">Historical orthography</option>
                <option value="phrase">Exact phrase (n&ge;2)</option>
                <option value="pos:noun">POS: Noun (_NOUN)</option>
                <option value="pos:verb">POS: Verb (_VERB)</option>
                <option value="pos:adj">POS: Adjective (_ADJ)</option>
              </select>
            </label>

            <label>
              Metric:
              <select value={mode} onChange={(e) => setMode(e.target.value as MetricMode)}>
                <option value="ppm">Normalized (ppm)</option>
                <option value="raw_match">Raw match count</option>
                <option value="doc_rate_ppm">Volume / doc rate (ppm)</option>
                <option value="volume_count">Raw volume / doc count</option>
              </select>
            </label>

            <label>
              Smoothing:
              <select value={smooth} onChange={(e) => setSmooth(Number(e.target.value))}>
                <option value={1}>Raw (1 yr)</option>
                <option value={3}>3-year window</option>
                <option value={7}>7-year window</option>
              </select>
            </label>

            <label>
              Start:
              <input
                type="number"
                value={startYear}
                min={1500}
                max={2025}
                onChange={(e) => setStartYear(Number(e.target.value))}
                className="year-input"
              />
            </label>
            <label>
              End:
              <input
                type="number"
                value={endYear}
                min={1500}
                max={2025}
                onChange={(e) => setEndYear(Number(e.target.value))}
                className="year-input"
              />
            </label>

            <label className="check-pill">
              <input type="checkbox" checked={showEvents} onChange={(e) => setShowEvents(e.target.checked)} />
              Events
            </label>
            <label className="check-pill">
              <input
                type="checkbox"
                checked={showChangePoints}
                onChange={(e) => setShowChangePoints(e.target.checked)}
              />
              Change-points
            </label>
          </div>
        </div>
      </section>

      {errorMsg && <div className="alert-error">{errorMsg}</div>}
      {queryData?.overlapping_warning && (
        <div className="alert-warn">
          <strong>Non-independence notice:</strong> {queryData.overlapping_warning}
        </div>
      )}
      {endYear > 2019 && (
        <div className="alert-warn">
          Years after 2019 exceed Google Books Ngram 20200217 span and are explicitly marked Unavailable (never extrapolated as observed).
        </div>
      )}

      {loading && <p className="loading-note">Querying partitioned Rust engine...</p>}

      {queryData && (
        <>
          <section className="panel-card">
            <div className="card-header">
              <div>
                <h2>
                  Series: <code>{queryData.term}</code>
                </h2>
                <span className="meta-line">
                  Category: {queryData.results[0]?.category ?? "n/a"} | In lexicon:{" "}
                  {String(queryData.results[0]?.in_lexicon ?? false)} | Query latency:{" "}
                  {queryData.results.reduce((a, r) => a + r.cost.elapsed_micros, 0)} us
                </span>
              </div>
              <div className="export-actions">
                <button
                  type="button"
                  className="secondary-btn"
                  onClick={() =>
                    downloadBlob(
                      buildProvenanceCsv(queryData.results, lexiconSha),
                      `wordstrata_${term.replace(/\s+/g, "_")}.csv`,
                      "text/csv",
                    )
                  }
                >
                  Export CSV + Provenance
                </button>
                <button
                  type="button"
                  className="secondary-btn"
                  onClick={() =>
                    downloadBlob(
                      JSON.stringify({ lexicon_sha256: lexiconSha, data: queryData }, null, 2),
                      `wordstrata_${term.replace(/\s+/g, "_")}.json`,
                      "application/json",
                    )
                  }
                >
                  Export JSON
                </button>
              </div>
            </div>

            <TimeSeriesChart
              results={queryData.results}
              mode={mode}
              smoothingWindow={smooth}
              startYear={startYear}
              endYear={endYear}
              showEvents={showEvents}
              showChangePoints={showChangePoints}
            />

            <div className="cli-box">
              <span>CLI Reproducible Export:</span>
              <code>{cliCommand}</code>
            </div>
          </section>

          <section className="panel-card">
            <h3>Comparative Regional &amp; Reference Small Multiples</h3>
            <SmallMultiplesPanel results={queryData.results} mode={mode} />
          </section>

          <MissingnessHeatmap results={queryData.results} />
        </>
      )}

      <div className="split-panels">
        <SpellingNetworkPanel
          term={term}
          pairs={variants}
          onSelectTerm={(t) => {
            setSearchInput(t);
            setTerm(t);
          }}
        />
        <DenominatorAuditPanel corpus={primaryCorpus} rows={denomRows} />
      </div>

      <ZipfAndCategoryPanel
        zipf={zipf}
        categories={categories}
        onSelectTerm={(t) => {
          setSearchInput(t);
          setTerm(t);
        }}
      />

      <CompositionLabPanel
        defaultCorpus={primaryCorpus}
        startYear={startYear}
        endYear={endYear}
      />

      <div className="split-panels">
        <PosComparisonPanel
          term={term}
          corpus={primaryCorpus}
          startYear={startYear}
          endYear={endYear}
        />
        <CohortSurvivalPanel seriesResult={queryData?.results[0]} />
      </div>

      <ProvenanceComparePanel queryData={queryData} lexiconSha={lexiconSha} />

      <div className="split-panels">
        <WildcardExplorerPanel
          defaultCorpus={primaryCorpus}
          startYear={startYear}
          endYear={endYear}
          onSelectTerm={(t) => {
            setSearchInput(t);
            setTerm(t);
          }}
        />
        <InflectionFamilyPanel
          term={term}
          corpus={primaryCorpus}
          startYear={startYear}
          endYear={endYear}
          onSelectTerm={(t) => {
            setSearchInput(t);
            setTerm(t);
          }}
        />
      </div>

      <div className="split-panels">
        <ChangepointBenchPanel seriesResult={queryData?.results[0]} />
        <CausalLagPanel queryData={queryData} />
      </div>

      <div className="split-panels">
        <CorpusAuditPanel corpus={primaryCorpus} />
        <TurnoverRboPanel
          corpusA={primaryCorpus}
          corpusB={secondaryCorpus}
          onSelectTerm={(t) => {
            setSearchInput(t);
            setTerm(t);
          }}
        />
      </div>

      <ZipfMandelbrotPanel
        corpus={primaryCorpus}
        zipf={zipf}
        onSelectTerm={(t) => {
          setSearchInput(t);
          setTerm(t);
        }}
      />

      <div className="split-panels">
        <CorpusComparatorPanel
          term={term}
          corpusA={primaryCorpus}
          corpusB={secondaryCorpus}
          startYear={startYear}
          endYear={endYear}
        />
        <ForecastWorkbenchPanel seriesResult={queryData?.results[0]} />
      </div>

      <div className="split-panels">
        <OcrLatticePanel
          term={term}
          onSelectTerm={(t) => {
            setSearchInput(t);
            setTerm(t);
          }}
        />
        <PhoneticVariantsPanel
          term={term}
          onSelectTerm={(t) => {
            setSearchInput(t);
            setTerm(t);
          }}
        />
      </div>

      <CohortMatrixTable
        corpus={primaryCorpus}
        startYear={startYear}
        endYear={endYear}
        onSelectTerm={(t) => {
          setSearchInput(t);
          setTerm(t);
        }}
      />

      <div className="split-panels">
        <CausalItsPanel seriesResult={queryData?.results[0]} />
        <CorpusTimelineModal seriesResult={queryData?.results[0]} />
      </div>

      <div className="split-panels">
        <SpilloverNetworkPanel queryData={queryData} />
        <SurvivalCurvePanel queryData={queryData} />
      </div>

      <div className="split-panels">
        <PosDriftPanel
          term={term}
          corpus={primaryCorpus}
          startYear={startYear}
          endYear={endYear}
        />
        <EventStudyPanel queryData={queryData} />
      </div>

      <div className="split-panels">
        <AnomalyAuditPanel queryData={queryData} />
        <LexicalWavePanel
          term={term}
          corpus={primaryCorpus}
          startYear={startYear}
          endYear={endYear}
        />
      </div>

      <LexicalMetricsCard queryData={queryData} />

      <CorpusHealthBar corpus={primaryCorpus} />

      <ExportStudioPanel
        queryData={queryData}
        lexiconSha={lexiconSha}
        selectedCorpora={selectedCorpora}
        view={view}
        startYear={startYear}
        endYear={endYear}
      />

      <StudyExplorerPanel />

      <DiagnosticsBar
        queryData={queryData}
        corporaList={corporaList}
        onStepYearWindow={(delta) => {
          setStartYear((s) => Math.max(1500, Math.min(2000, s + delta)));
          setEndYear((e) => Math.max(1550, Math.min(2024, e + delta)));
        }}
      />
    </div>
  );
};
