import type {
  BatchQueryItem,
  BatchQueryResponse,
  CategoryYearMass,
  CorpusAuditResponse,
  CorpusCompareResponse,
  CorpusId,
  CorpusInfo,
  DenominatorRow,
  HealthResponse,
  LexiconSearchHit,
  MultiCorpusSeriesResult,
  DslEvalResult,
  InflectionBreakdown,
  PhoneticsResponse,
  VariantPair,
  WildcardQueryResult,
  ZipfRankEntry,
} from "./types";

async function fetchJson<T>(url: string, init?: RequestInit): Promise<T> {
  const resp = await fetch(url, init);
  if (!resp.ok) {
    const txt = await resp.text();
    throw new Error(`HTTP ${resp.status}: ${txt}`);
  }
  return (await resp.json()) as T;
}

export const api = {
  health: () => fetchJson<HealthResponse>("/api/v1/health"),
  corpora: () => fetchJson<{ corpora: CorpusInfo[] }>("/api/v1/corpora"),
  denominators: (corpus: CorpusId) =>
    fetchJson<{ corpus: CorpusId; persistent_version: string; rows: DenominatorRow[] }>(
      `/api/v1/denominators?corpus=${encodeURIComponent(corpus)}`,
    ),
  searchLexicon: (q: string, mode: "prefix" | "fuzzy" = "prefix", limit = 20) =>
    fetchJson<{ mode: string; results: LexiconSearchHit[] }>(
      `/api/v1/lexicon/search?q=${encodeURIComponent(q)}&mode=${mode}&limit=${limit}`,
    ),
  variants: (term: string, signal?: AbortSignal) =>
    fetchJson<{ query: string; entry: unknown; variant_pairs: VariantPair[] }>(
      `/api/v1/lexicon/variants?term=${encodeURIComponent(term)}`,
      { signal },
    ),
  querySeries: (
    term: string,
    corpora: CorpusId[],
    view: string,
    start: number,
    end: number,
    signal?: AbortSignal,
  ) =>
    fetchJson<{ lexicon_sha256: string; data: MultiCorpusSeriesResult }>(
      `/api/v1/query?term=${encodeURIComponent(term)}&corpora=${encodeURIComponent(corpora.join(","))}&view=${encodeURIComponent(view)}&start=${start}&end=${end}`,
      { signal },
    ),
  categories: (corpus: CorpusId) =>
    fetchJson<{ corpus: CorpusId; category_annual_mass: Record<string, Record<string, CategoryYearMass>> }>(
      `/api/v1/categories?corpus=${encodeURIComponent(corpus)}`,
    ),
  zipf: (corpus: CorpusId, limit = 150) =>
    fetchJson<{ corpus: CorpusId; rows: ZipfRankEntry[] }>(
      `/api/v1/zipf?corpus=${encodeURIComponent(corpus)}&limit=${limit}`,
    ),
  studies: () => fetchJson<{ studies: unknown[]; [key: string]: unknown }>("/api/v1/studies"),
  compose: (expr: string, corpus: CorpusId, start: number, end: number) =>
    fetchJson<DslEvalResult>(
      `/api/v1/compose?expr=${encodeURIComponent(expr)}&corpus=${encodeURIComponent(corpus)}&start=${start}&end=${end}`,
    ),
  wildcard: (pattern: string, corpus: CorpusId, start: number, end: number, limit = 20) =>
    fetchJson<WildcardQueryResult>(
      `/api/v1/wildcard?pattern=${encodeURIComponent(pattern)}&corpus=${encodeURIComponent(corpus)}&start=${start}&end=${end}&limit=${limit}`,
    ),
  inflections: (term: string, corpus: CorpusId, start: number, end: number) =>
    fetchJson<InflectionBreakdown>(
      `/api/v1/inflections?term=${encodeURIComponent(term)}&corpus=${encodeURIComponent(corpus)}&start=${start}&end=${end}`,
    ),
  audit: (corpus: CorpusId) =>
    fetchJson<CorpusAuditResponse>(`/api/v1/audit?corpus=${encodeURIComponent(corpus)}`),
  compare: (term: string, corpusA: CorpusId, corpusB: CorpusId, start: number, end: number) =>
    fetchJson<CorpusCompareResponse>(
      `/api/v1/compare?term=${encodeURIComponent(term)}&corpus_a=${encodeURIComponent(corpusA)}&corpus_b=${encodeURIComponent(corpusB)}&start=${start}&end=${end}`,
    ),
  phonetics: (term: string, limit = 18) =>
    fetchJson<PhoneticsResponse>(
      `/api/v1/phonetics?term=${encodeURIComponent(term)}&limit=${limit}`,
    ),
  batch: (requests: BatchQueryItem[]) =>
    fetchJson<BatchQueryResponse>("/api/v1/batch", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ requests }),
    }),
};
