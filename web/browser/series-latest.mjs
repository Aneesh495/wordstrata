import assert from 'node:assert/strict';
import { createServer } from 'node:http';
import { readFile } from 'node:fs/promises';
import { chromium } from 'playwright';

const dist = new URL('../dist/', import.meta.url);
const contentTypes = {
  html: 'text/html', js: 'text/javascript', css: 'text/css',
};
const server = createServer(async (request, response) => {
  try {
    const { pathname } = new URL(request.url, 'http://localhost');
    if (!/^\/(?:assets\/[a-zA-Z0-9_.-]+)?$/.test(pathname)) throw new Error('Not found');
    const filename = pathname === '/' ? 'index.html' : pathname.slice(1);
    const data = await readFile(new URL(filename, dist));
    response.writeHead(200, { 'Content-Type': contentTypes[filename.split('.').at(-1)] });
    response.end(data);
  } catch {
    response.writeHead(404).end();
  }
});
await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));

let browser;
try {
  browser = await chromium.launch(process.env.CHROMIUM ? { executablePath: process.env.CHROMIUM } : {});
  const page = await browser.newPage({ viewport: { width: 390, height: 844 } });
  page.setDefaultTimeout(8000);
  const failures = [];
  page.on('pageerror', error => failures.push(error.message));
  const gates = new Map();
  const hold = term => {
    let seen, release, settle;
    const requested = new Promise(resolve => { seen = resolve; });
    const gate = new Promise(resolve => { release = resolve; });
    const responded = new Promise(resolve => { settle = resolve; });
    gates.set(term, { seen, gate, settle });
    return { requested, release, responded };
  };
  const observed = (year, ppm) => ({ year, corpus: 'eng-us-2020', view: 'case_folded',
    status: { status: 'observed', ppm, match_count: 1, volume_count: 1, doc_rate_ppm: null },
  });
  const censored = (year, ppm) => ({ year, corpus: 'eng-us-2020', view: 'case_folded',
    status: { status: 'censored_below_threshold', upper_bound_corpus_total: 40, upper_bound_ppm: ppm },
  });
  const withGaps = {
    query: 'gapcheck', canonical_term: 'gapcheck', in_lexicon: true, lexeme_id: 1,
    category: 'common_word', corpus: 'eng-us-2020', corpus_version: 'fixture',
    view: 'case_folded', partition_complete: false,
    series: [observed(1900, 1), observed(1901, 3), observed(1903, 9), observed(1904, 11),
      censored(1905, 0.1), censored(1906, 0.2)],
    summary: { start_year: 1900, end_year: 1906, total_years: 7, observed_years: 4,
      censored_years: 2, unavailable_years: 1, measurable_zero_years: 0,
      total_match_count: 4, total_volume_count: 4, peak_year: 1904, peak_ppm: 11,
      mean_observed_ppm: 6 },
    cost: { cache_hits: 0, cache_misses: 0, disk_bytes_read: 0, elapsed_micros: 0 },
  };
  const series = term => ({
    lexicon_sha256: 'fixture',
    data: { term, results: term === 'gapcheck' ? [withGaps] : [], overlapping_warning: null },
  });
  await page.route('**/api/v1/**', async route => {
    const url = new URL(route.request().url());
    const name = url.pathname.slice('/api/v1/'.length);
    const term = url.searchParams.get('term');
    if (name === 'query') {
      const paused = gates.get(term);
      if (paused) {
        paused.seen();
        await paused.gate;
      }
      try {
        if (term === 'oldererror') await route.fulfill({ status: 503, body: 'old request failed' });
        else await route.fulfill({ json: series(term) });
      } catch (error) {
        // Aborted stale queries may be gone from Chromium before fulfillment.
        if (!paused) throw error;
      } finally {
        paused?.settle();
      }
    } else if (name === 'health') {
      await route.fulfill({ json: { lexicon_entries: 0, corpora_count: 0, lexicon_sha256: 'fixture' } });
    } else if (name === 'corpora') {
      await route.fulfill({ json: { corpora: [] } });
    } else if (name === 'lexicon/search') {
      await route.fulfill({ json: { results: [] } });
    } else if (name === 'lexicon/variants') {
      await route.fulfill({ json: { variant_pairs: [] } });
    } else {
      await route.fulfill({ status: 404, body: 'not used by this fixture' });
    }
  });

  const search = async word => {
    await page.getByRole('textbox', { name: 'Lexical term or phrase' }).fill(word);
    await page.getByRole('button', { name: 'Analyze Series' }).click();
  };
  const heading = word => page.getByRole('heading', { name: `Series: ${word}` });
  const loading = page.getByText('Querying partitioned Rust engine...');
  // Let the old request finish (or confirm its abort) and drain UI rendering.
  const finish = async ({ release, responded }) => {
    release();
    await responded;
    await page.evaluate(() => new Promise(resolve =>
      requestAnimationFrame(() => requestAnimationFrame(resolve))));
  };

  await page.goto(`http://127.0.0.1:${server.address().port}/`);
  await heading('colour').waitFor();
  const slow = hold('older');
  await search('older');
  await slow.requested;
  const newer = hold('newer');
  await search('newer');
  await newer.requested;
  newer.release();
  await heading('newer').waitFor();
  await finish(slow);
  assert.equal(await heading('newer').isVisible(), true, 'late success must not replace the current series');

  const bad = hold('oldererror');
  await search('oldererror');
  await bad.requested;
  const last = hold('final');
  await search('final');
  await last.requested;
  await finish(bad);
  assert.equal(await loading.isVisible(), true, 'a stale failure must not clear current loading');
  assert.equal(await page.getByText('HTTP 503: old request failed').isVisible(), false);
  last.release();
  await heading('final').waitFor();
  await search('gapcheck');
  await heading('gapcheck').waitFor();
  const chart = page.getByRole('img', { name: 'Annual lexical trajectory chart with censored and unavailable gap bands' });
  await chart.waitFor();
  assert.equal(await chart.locator('path[stroke="#1b4d7e"]').count(), 2,
    'an omitted year must split the visible series path');
  assert.equal(await chart.locator('rect[fill="rgba(251, 191, 36, 0.14)"]').count(), 2,
    'different censor bounds must remain separate on the visible chart');
  assert.deepEqual(failures, []);
  console.log('Verified that newer series, load state and errors take precedence over older requests.');
} finally {
  await browser?.close();
  await new Promise(resolve => server.close(resolve));
}
