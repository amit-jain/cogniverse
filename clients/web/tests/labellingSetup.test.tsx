// @vitest-environment jsdom
import type { IncomingMessage, ServerResponse } from 'node:http';
import type { ReactNode } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { EvaluationView } from '../src/client/ops/EvaluationView';
import { GoldenDatasetTab } from '../src/client/ops/framework/GoldenDatasetTab';
import { RoutingView } from '../src/client/ops/RoutingView';
import { resetTenant } from '../src/client/tenant';
import { createApp } from '../src/server/app';
import type { ServerConfig } from '../src/server/config';
import { deadUrl, json, runtimeServer, withAdmin } from './fakeRuntime';

const realFetch = globalThis.fetch;

/** A request the runtime received: method, path with query, content type and parsed JSON body. */
interface Seen {
  method: string;
  url: string;
  type: string | undefined;
  body: unknown;
}

function config(runtimeUrl: string): ServerConfig {
  return {
    runtimeUrl,
    port: 4000,
    host: '127.0.0.1',
    clientDir: '/nonexistent',
    harnessKeyTtlS: 3600,
    runtimeBodyTimeoutS: 300,
    threadRestoreTimeoutS: 30,
  };
}

/** Sends the page's requests through the web server to ``runtimeUrl``. */
function behindWebServer(runtimeUrl: string) {
  const app = createApp(config(runtimeUrl), realFetch);
  vi.stubGlobal('fetch', (input: RequestInfo | URL, init?: RequestInit) => app.request(input, init));
}

/**
 * The runtime behind the web server, with ``tenant`` registered: every
 * request but the tenant registry's is recorded once its body has arrived
 * and answered by ``answer``. Returns the recorded requests.
 */
async function runtime(tenant: string, answer: (seen: Seen, res: ServerResponse) => void): Promise<Seen[]> {
  const seen: Seen[] = [];
  const [route] = withAdmin([tenant], (req: IncomingMessage, res: ServerResponse) => {
    let text = '';
    req.on('data', (chunk) => (text += chunk));
    req.on('end', () => {
      if (req.url === '/admin/organizations') return json(res, 200, { organizations: [] });
      const request = {
        method: req.method ?? '',
        url: req.url ?? '',
        type: req.headers['content-type'],
        body: text ? JSON.parse(text) : null,
      };
      seen.push(request);
      answer(request, res);
    });
  });
  behindWebServer(await runtimeServer(route));
  return seen;
}

let root: Root | undefined;

function mount(tenant: string, element: ReactNode) {
  resetTenant(tenant);
  const container = document.createElement('div');
  document.body.appendChild(container);
  root = createRoot(container);
  root.render(element);
}

afterEach(() => {
  root?.unmount();
  root = undefined;
  document.body.innerHTML = '';
  vi.unstubAllGlobals();
});

const until = (assertion: () => void, timeout = 5000) => vi.waitFor(assertion, { timeout, interval: 10 });
/** Gives a late request time to arrive before asserting none did. */
const settle = () => new Promise((resolve) => setTimeout(resolve, 200));

function region(name: string): HTMLElement {
  const found = document.querySelector<HTMLElement>(`section[aria-label="${name}"]`);
  if (!found) throw new Error(`No region ${name}`);
  return found;
}

const textOf = (scope: ParentNode, selector: string) =>
  [...scope.querySelectorAll(selector)].map((element) => element.textContent);

function button(scope: ParentNode, name: string): HTMLButtonElement {
  const found = [...scope.querySelectorAll<HTMLButtonElement>('button')].find(
    (candidate) => (candidate.getAttribute('aria-label') ?? candidate.textContent) === name,
  );
  if (!found) throw new Error(`No button ${name}`);
  return found;
}

function chooseFile(scope: ParentNode, name: string, text: string) {
  const input = scope.querySelector<HTMLInputElement>('input[type="file"]')!;
  Object.defineProperty(input, 'files', {
    value: [new File([text], name, { type: 'application/json' })],
    configurable: true,
  });
  input.dispatchEvent(new Event('change', { bubbles: true }));
}

/** The facts of a ``dl`` as term/description pairs. */
function facts(label: string): [string | null, string | null][] {
  const list = document.querySelector(`dl[aria-label="${label}"]`);
  if (!list) return [];
  const terms = textOf(list, 'dt');
  const values = textOf(list, 'dd');
  return terms.map((term, index) => [term, values[index]]);
}

const GOLDEN_ROWS = [
  { query: ' sunset over the sea ', expected_videos: 'sunset, beach', source: 'qa.json', modality: 'video', set: 'qa' },
  { query: 'a red car', expected_videos: ['red_car', 'garage'], modality: 'image', set: 'cars' },
];

const missing = (tenant: string) => ({
  detail: {
    error: 'golden_set_missing',
    message: `Tenant ${tenant} has no golden set. Upload one with PUT /admin/tenants/${tenant}/golden_set_ground_truth.`,
  },
});

const UNSEARCHED = {
  golden_queries: 2,
  strategies: [],
  queries: [],
  unsearched_queries: ['sunset over the sea', 'a red car'],
  failed_searches: 0,
  unscored_searches: 0,
};

const evaluationRead = (tenant: string) =>
  `GET /admin/tenant/${encodeURIComponent(tenant)}/evaluation/golden?lookback_hours=168`;

/** Answers the golden evaluation (missing until a golden set is saved) and
 * golden set saves; the save answers ``saved`` (``row_count``, ``version``)
 * or the given failure. */
function goldenSetRuntime(
  tenant: string,
  save: { status: number; body: unknown } | ((res: ServerResponse) => void),
) {
  let stored = false;
  return runtime(tenant, (request, res) => {
    if (request.method === 'GET' && request.url.includes('/evaluation/golden'))
      return stored ? json(res, 200, UNSEARCHED) : json(res, 404, missing(tenant));
    if (request.method === 'PUT') {
      if (typeof save === 'function') {
        stored = true;
        return save(res);
      }
      stored = save.status === 200;
      return json(res, save.status, save.body);
    }
    json(res, 404, { detail: 'Not Found' });
  });
}

const savedBody = (tenant: string, rows: number, version: number) => ({
  tenant_id: tenant,
  row_count: rows,
  version,
  active: { version },
});

describe('saving the golden set from the Evaluation view', { timeout: 20000 }, () => {
  it('sends the chosen file to the tenant golden set route, says what was stored and reads the evaluation again', async () => {
    const tenant = 'acme:golden';
    const seen = await goldenSetRuntime(tenant, { status: 200, body: savedBody(tenant, 2, 4) });
    mount(tenant, <EvaluationView />);

    await until(() =>
      expect(textOf(region(`Golden set evaluation of ${tenant}`), '[role="alert"]')).toEqual([
        `Tenant ${tenant} has no golden set. Upload one with PUT /admin/tenants/${tenant}/golden_set_ground_truth.`,
      ]),
    );
    const upload = region('Upload golden set');
    expect(textOf(upload, 'p.muted')).toEqual([
      'A JSON array of rows, each a query, its expected_videos, the modality it is searched on and the set it is scored in. Saving replaces the golden set the evaluation scores searches against.',
    ]);
    expect(button(upload, 'Save golden set').disabled).toBe(true);

    chooseFile(upload, 'golden.json', JSON.stringify(GOLDEN_ROWS));
    await until(() =>
      expect(textOf(upload, 'p.muted')).toEqual([
        'A JSON array of rows, each a query, its expected_videos, the modality it is searched on and the set it is scored in. Saving replaces the golden set the evaluation scores searches against.',
        `golden.json holds 2 rows; saving makes them the golden set of ${tenant}.`,
      ]),
    );
    button(upload, 'Save golden set').click();

    await until(() =>
      expect(textOf(upload, '[role="status"]')).toEqual([`Saved 2 rows as version 4 of the golden set of ${tenant}.`]),
    );
    await until(() =>
      expect(facts('Evaluation summary')).toEqual([
        ['Golden queries', '2'],
        ['Searched', '0'],
        ['Not searched', '2'],
        ['Failed searches', '0'],
        ['Unscored searches', '0'],
      ]),
    );
    expect(textOf(region(`Golden set evaluation of ${tenant}`), '[role="alert"]')).toEqual([]);
    expect(seen).toEqual([
      { method: 'GET', url: evaluationRead(tenant).slice(4), type: undefined, body: null },
      {
        method: 'PUT',
        url: '/admin/tenants/acme%3Agolden/golden_set_ground_truth',
        type: 'application/json',
        body: GOLDEN_ROWS,
      },
      { method: 'GET', url: evaluationRead(tenant).slice(4), type: undefined, body: null },
    ]);
  });

  it("shows the runtime's refusal and keeps the evaluation as it was", async () => {
    const tenant = 'acme:refused';
    const seen = await goldenSetRuntime(tenant, {
      status: 400,
      body: { detail: 'golden_set_ground_truth row 2 missing expected_videos' },
    });
    mount(tenant, <EvaluationView />);
    const upload = await vi.waitFor(() => region('Upload golden set'));
    chooseFile(upload, 'golden.json', JSON.stringify([GOLDEN_ROWS[0], { query: 'a red car' }]));
    await until(() => expect(button(upload, 'Save golden set').disabled).toBe(false));
    button(upload, 'Save golden set').click();

    await until(() =>
      expect(textOf(upload, '[role="alert"]')).toEqual(['golden_set_ground_truth row 2 missing expected_videos']),
    );
    await settle();
    expect(textOf(upload, '[role="status"]')).toEqual([]);
    expect(seen.map((request) => `${request.method} ${request.url}`)).toEqual([
      evaluationRead(tenant),
      'PUT /admin/tenants/acme%3Arefused/golden_set_ground_truth',
    ]);
  });

  it('names a file that is not a JSON array of rows and never sends it', async () => {
    const tenant = 'acme:badfile';
    const seen = await goldenSetRuntime(tenant, { status: 200, body: savedBody(tenant, 1, 1) });
    mount(tenant, <EvaluationView />);
    const upload = await vi.waitFor(() => region('Upload golden set'));

    chooseFile(upload, 'golden.csv', 'query,expected_videos\na red car,red_car');
    await until(() => expect(textOf(upload, '[role="alert"]')).toEqual(['golden.csv is not valid JSON.']));
    expect(button(upload, 'Save golden set').disabled).toBe(true);
    chooseFile(upload, 'golden.json', '{"query": "a red car", "expected_videos": ["red_car"]}');
    await until(() =>
      expect(textOf(upload, '[role="alert"]')).toEqual([
        'golden.json is not a golden set: it holds no JSON array of rows.',
      ]),
    );
    expect(button(upload, 'Save golden set').disabled).toBe(true);
    await settle();
    expect(seen.map((request) => `${request.method} ${request.url}`)).toEqual([evaluationRead(tenant)]);
  });

  it('sends one save while one is in flight, however often Save is pressed', async () => {
    const tenant = 'acme:inflight';
    let release: () => void = () => {};
    const seen = await goldenSetRuntime(tenant, (res) => {
      release = () => json(res, 200, savedBody(tenant, 2, 1));
    });
    mount(tenant, <EvaluationView />);
    const upload = await vi.waitFor(() => region('Upload golden set'));
    chooseFile(upload, 'golden.json', JSON.stringify(GOLDEN_ROWS));
    await until(() => expect(button(upload, 'Save golden set').disabled).toBe(false));

    button(upload, 'Save golden set').click();
    await until(() => expect(seen.filter((request) => request.method === 'PUT')).toHaveLength(1));
    expect(button(upload, 'Saving…').disabled).toBe(true);
    button(upload, 'Saving…').click();
    button(upload, 'Saving…').click();
    await settle();
    expect(seen.filter((request) => request.method === 'PUT')).toHaveLength(1);

    release();
    await until(() =>
      expect(textOf(upload, '[role="status"]')).toEqual([`Saved 2 rows as version 1 of the golden set of ${tenant}.`]),
    );
    expect(button(upload, 'Save golden set').disabled).toBe(false);
  });

  it('says the runtime did not answer when it is down', async () => {
    const tenant = 'acme:down';
    const url = await deadUrl();
    behindWebServer(url);
    mount(tenant, <EvaluationView />);
    const upload = await vi.waitFor(() => region('Upload golden set'));
    chooseFile(upload, 'golden.json', JSON.stringify(GOLDEN_ROWS));
    await until(() => expect(button(upload, 'Save golden set').disabled).toBe(false));
    button(upload, 'Save golden set').click();

    await until(() =>
      expect(textOf(upload, '[role="alert"]')).toEqual([
        `The Cogniverse runtime at ${url} did not answer (TypeError).`,
      ]),
    );
    expect(textOf(upload, '[role="status"]')).toEqual([]);
  });
});

describe('saving a built golden dataset as the golden set', { timeout: 20000 }, () => {
  it("sends each built query with its expected videos to the tenant's golden set route", async () => {
    const tenant = 'acme:built';
    const seen = await runtime(tenant, (request, res) => {
      if (request.method === 'POST')
        return json(res, 200, {
          dataset: {
            'sunset over the sea': {
              expected_videos: ['sunset_reel', 'beach'],
              relevance_scores: { sunset_reel: 1, beach: 0.5 },
              avg_relevance: 1,
              profile: 'video_colpali',
              modality: 'video',
              timestamp: '2026-10-08T09:05:07+00:00',
            },
            'harbour tour': {
              expected_videos: ['harbour_tour'],
              relevance_scores: { harbour_tour: 1 },
              avg_relevance: 0.8,
              profile: 'video_embeddinggemma2',
              modality: 'video',
              timestamp: '2026-10-08T09:06:00+00:00',
            },
          },
          untitled_results: 0,
          unplaced_searches: 0,
        });
      json(res, 200, savedBody(tenant, 2, 3));
    });
    mount(tenant, <GoldenDatasetTab tenant={tenant} onBuilt={() => {}} />);
    (await vi.waitFor(() => button(document, 'Build golden dataset'))).click();
    await until(() => expect(textOf(document, '[role="status"]')).toEqual(['Built a golden dataset of 2 queries.']));

    const save = region('Golden set');
    expect(textOf(save, 'p.muted')).toEqual([
      `Saving replaces the golden set of ${tenant} the Evaluation view scores searches against.`,
    ]);
    button(save, 'Save as golden set').click();
    await until(() =>
      expect(textOf(save, '[role="status"]')).toEqual([`Saved 2 rows as version 3 of the golden set of ${tenant}.`]),
    );
    expect(seen).toEqual([
      {
        method: 'POST',
        url: '/admin/tenant/acme%3Abuilt/golden-dataset',
        type: 'application/json',
        body: { min_rating: 0.8, lookback_days: 30 },
      },
      {
        method: 'PUT',
        url: '/admin/tenants/acme%3Abuilt/golden_set_ground_truth',
        type: 'application/json',
        body: [
          { query: 'sunset over the sea', expected_videos: ['sunset_reel', 'beach'], modality: 'video', set: 'annotated' },
          { query: 'harbour tour', expected_videos: ['harbour_tour'], modality: 'video', set: 'annotated' },
        ],
      },
    ]);
  });

  it('says how many results and searches the build left out', async () => {
    const tenant = 'acme:builtleftout';
    await runtime(tenant, (request, res) => {
      if (request.method === 'POST')
        return json(res, 200, {
          dataset: {
            'harbour tour': {
              expected_videos: ['harbour_tour'],
              relevance_scores: { harbour_tour: 1 },
              avg_relevance: 0.8,
              profile: 'video_embeddinggemma2',
              modality: 'video',
              timestamp: '2026-10-08T09:06:00+00:00',
            },
          },
          untitled_results: 2,
          unplaced_searches: 1,
        });
      json(res, 500, {});
    });
    mount(tenant, <GoldenDatasetTab tenant={tenant} onBuilt={() => {}} />);
    (await vi.waitFor(() => button(document, 'Build golden dataset'))).click();
    await until(() => expect(textOf(document, '[role="status"]')).toEqual(['Built a golden dataset of 1 queries.']));

    expect(textOf(region('Golden dataset builder'), 'p.muted')).toEqual([
      "Ground truth from the tenant's annotated searches.",
      '2 annotated results carry no source title and were left out.',
      '1 annotated searches ran on a profile of no searchable modality and were left out.',
    ]);
  });

  it("shows the runtime's refusal of the save", async () => {
    const tenant = 'acme:builtrefused';
    await runtime(tenant, (request, res) => {
      if (request.method === 'POST')
        return json(res, 200, {
          dataset: {
            'harbour tour': {
              expected_videos: ['harbour_tour'],
              relevance_scores: { harbour_tour: 1 },
              avg_relevance: 0.8,
              profile: 'video_embeddinggemma2',
              modality: 'video',
              timestamp: '2026-10-08T09:06:00+00:00',
            },
          },
          untitled_results: 0,
          unplaced_searches: 0,
        });
      json(res, 503, {
        detail: {
          error: 'store_unavailable',
          message: 'The golden_set_ground_truth store did not answer; retry.',
          failure: 'ConnectError',
          store: 'golden_set_ground_truth',
          tenant_id: tenant,
        },
      });
    });
    mount(tenant, <GoldenDatasetTab tenant={tenant} onBuilt={() => {}} />);
    (await vi.waitFor(() => button(document, 'Build golden dataset'))).click();
    const save = await vi.waitFor(() => region('Golden set'));
    button(save, 'Save as golden set').click();
    await until(() =>
      expect(textOf(save, '[role="alert"]')).toEqual(['The golden_set_ground_truth store did not answer; retry.']),
    );
    expect(textOf(save, '[role="status"]')).toEqual([]);
  });
});

const NO_DECISIONS = {
  project: 'cogniverse-acme',
  total: 0,
  successes: 0,
  failures: 0,
  ambiguous: 0,
  unreadable: 0,
  accuracy: null,
  confidence_calibration: null,
  latency_ms: { mean: null, p50: null, p95: null },
  per_agent: [],
  decisions: [],
};

const FAILED = {
  span_id: '00000000000000a1',
  start_time: '2026-10-05T10:15:00+00:00',
  query: 'play something relaxing',
  chosen_agent: 'search_agent',
  confidence: 0.3,
  outcome: 'failure',
  priority: 'high',
  reason: 'Failure with low confidence (0.30)',
};
const UNSURE = {
  span_id: '00000000000000b2',
  start_time: '2026-10-05T10:20:00+00:00',
  query: 'summarize the lecture',
  chosen_agent: 'search_agent',
  confidence: 0.5,
  outcome: 'success',
  priority: 'medium',
  reason: 'Success but low confidence (0.50) - verify correctness',
};

const queued = (tenant: string, candidate: typeof FAILED) => ({
  requests: [
    {
      span_id: candidate.span_id,
      timestamp: candidate.start_time,
      query: candidate.query,
      chosen_agent: candidate.chosen_agent,
      routing_confidence: candidate.confidence,
      outcome: candidate.outcome,
      priority: candidate.priority,
      reason: candidate.reason,
      context: {},
      agent_type: 'routing',
      tenant_id: tenant,
    },
  ],
});

/** The routing view's reads, two decisions needing review, and enqueues
 * answered by ``enqueue``. */
function routingRuntime(tenant: string, enqueue: (request: Seen, res: ServerResponse) => void) {
  return runtime(tenant, (request, res) => {
    const path = request.url.split('?')[0];
    if (path.endsWith('/routing-decisions')) return json(res, 200, NO_DECISIONS);
    if (path === '/agents/annotations/labels') return json(res, 200, { labels: ['correct', 'wrong'] });
    if (path.endsWith('/label-statistics'))
      return json(res, 200, { total: 0, human_reviewed: 0, pending_review: 0, by_label: {} });
    if (path.endsWith('/annotation-candidates')) return json(res, 200, { candidates: [FAILED, UNSURE] });
    if (path === '/agents/annotations/queue/enqueue') return enqueue(request, res);
    json(res, 404, { detail: 'Not Found' });
  });
}

async function findCandidates(): Promise<HTMLElement> {
  const labelling = await vi.waitFor(() => region('Labelling'));
  button(labelling, 'Find decisions needing review').click();
  await until(() => expect(labelling.querySelectorAll('table[aria-label="Decisions needing review"] tbody tr')).toHaveLength(2));
  return labelling;
}

const enqueues = (seen: Seen[]) => seen.filter((request) => request.url.startsWith('/agents/annotations/queue/'));

describe('adding a decision needing review to the annotation queue', { timeout: 20000 }, () => {
  it("sends the decision to the tenant's queue and says whether it was added or already queued", async () => {
    const tenant = 'acme:routing';
    const queuedSpans = new Set<string>();
    const seen = await routingRuntime(tenant, (request, res) => {
      const span = (request.body as { requests: { span_id: string }[] }).requests[0].span_id;
      const added = !queuedSpans.has(span);
      queuedSpans.add(span);
      json(res, 200, { enqueued: added ? 1 : 0, skipped: added ? 0 : 1, queue_total: queuedSpans.size });
    });
    mount(tenant, <RoutingView />);
    const labelling = await findCandidates();
    expect(
      [...labelling.querySelectorAll('table[aria-label="Decisions needing review"] tbody tr')].map((row) =>
        [...row.querySelectorAll('td')].at(-1)!.textContent,
      ),
    ).toEqual(['LabelAdd to queue', 'LabelAdd to queue']);

    button(labelling, `Add ${FAILED.span_id} to the annotation queue`).click();
    await until(() =>
      expect(textOf(document, '[role="status"]')).toEqual([
        `Added ${FAILED.span_id} to the annotation queue of ${tenant}.`,
      ]),
    );
    button(labelling, `Add ${FAILED.span_id} to the annotation queue`).click();
    await until(() =>
      expect(textOf(document, '[role="status"]')).toEqual([
        `${FAILED.span_id} is already in the annotation queue of ${tenant}.`,
      ]),
    );
    button(labelling, `Add ${UNSURE.span_id} to the annotation queue`).click();
    await until(() =>
      expect(textOf(document, '[role="status"]')).toEqual([
        `Added ${UNSURE.span_id} to the annotation queue of ${tenant}.`,
      ]),
    );
    const url = '/agents/annotations/queue/enqueue?tenant_id=acme%3Arouting';
    expect(enqueues(seen)).toEqual([
      { method: 'POST', url, type: 'application/json', body: queued(tenant, FAILED) },
      { method: 'POST', url, type: 'application/json', body: queued(tenant, FAILED) },
      { method: 'POST', url, type: 'application/json', body: queued(tenant, UNSURE) },
    ]);
    expect(textOf(labelling, '[role="alert"]')).toEqual([]);
  });

  it("shows the runtime's refusal for a tenant whose delete has begun, and adds nothing", async () => {
    const tenant = 'acme:gone';
    const seen = await routingRuntime(tenant, (_request, res) =>
      json(res, 410, {
        detail: {
          error: 'tenant_deleted',
          message: `Tenant ${tenant} has been deleted; its annotation requests are not queued until it is created again.`,
          failure: 'AnnotationTenantDeletedError',
          tenant_id: tenant,
        },
      }),
    );
    mount(tenant, <RoutingView />);
    const labelling = await findCandidates();
    button(labelling, `Add ${FAILED.span_id} to the annotation queue`).click();

    await until(() =>
      expect(textOf(labelling, '[role="alert"]')).toEqual([
        `Tenant ${tenant} has been deleted; its annotation requests are not queued until it is created again.`,
      ]),
    );
    expect(textOf(document, '[role="status"]')).toEqual([]);
    expect(enqueues(seen)).toEqual([
      {
        method: 'POST',
        url: '/agents/annotations/queue/enqueue?tenant_id=acme%3Agone',
        type: 'application/json',
        body: queued(tenant, FAILED),
      },
    ]);
  });

  it('shows a queue outage as the runtime names it, in place of the last addition', async () => {
    const tenant = 'acme:queuedown';
    let answered = 0;
    await routingRuntime(tenant, (_request, res) => {
      answered += 1;
      if (answered === 1) return json(res, 200, { enqueued: 1, skipped: 0, queue_total: 1 });
      json(res, 503, {
        detail: {
          error: 'annotation_queue_unavailable',
          message: 'The annotation queue did not answer; retry.',
          failure: 'AnnotationQueueUnavailableError',
          tenant_id: tenant,
        },
      });
    });
    mount(tenant, <RoutingView />);
    const labelling = await findCandidates();
    button(labelling, `Add ${FAILED.span_id} to the annotation queue`).click();
    await until(() =>
      expect(textOf(document, '[role="status"]')).toEqual([
        `Added ${FAILED.span_id} to the annotation queue of ${tenant}.`,
      ]),
    );
    button(labelling, `Add ${UNSURE.span_id} to the annotation queue`).click();
    await until(() =>
      expect(textOf(labelling, '[role="alert"]')).toEqual(['The annotation queue did not answer; retry.']),
    );
    expect(textOf(document, '[role="status"]')).toEqual([]);
  });

  it('sends one enqueue while one is in flight, whichever decision is pressed', async () => {
    const tenant = 'acme:queueinflight';
    let release: () => void = () => {};
    const seen = await routingRuntime(tenant, (_request, res) => {
      release = () => json(res, 200, { enqueued: 1, skipped: 0, queue_total: 1 });
    });
    mount(tenant, <RoutingView />);
    const labelling = await findCandidates();

    button(labelling, `Add ${FAILED.span_id} to the annotation queue`).click();
    await until(() => expect(enqueues(seen)).toHaveLength(1));
    expect(
      [FAILED, UNSURE].map((candidate) => button(labelling, `Add ${candidate.span_id} to the annotation queue`).disabled),
    ).toEqual([true, true]);
    button(labelling, `Add ${FAILED.span_id} to the annotation queue`).click();
    button(labelling, `Add ${UNSURE.span_id} to the annotation queue`).click();
    await settle();
    expect(enqueues(seen)).toHaveLength(1);

    release();
    await until(() =>
      expect(textOf(document, '[role="status"]')).toEqual([
        `Added ${FAILED.span_id} to the annotation queue of ${tenant}.`,
      ]),
    );
    expect(button(labelling, `Add ${UNSURE.span_id} to the annotation queue`).disabled).toBe(false);
  });
});
