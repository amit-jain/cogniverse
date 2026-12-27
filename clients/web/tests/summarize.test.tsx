// @vitest-environment jsdom
import type { IncomingMessage, ServerResponse } from 'node:http';
import { act } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { SummarizeResults, summarize, summaryAgent } from '../src/client/SearchSession';
import { RuntimeRequestError } from '../src/client/ops/http';
import { createApp } from '../src/server/app';
import type { ServerConfig } from '../src/server/config';
import { deadUrl, json, runtimeServer, withAdmin, type Admin } from './fakeRuntime';

const ACME = 'acme:prod';
const BETA = 'beta:dev';
const HIT = { id: 'd1', document_id: 'id:doc:doc::d1', score: 0.9, metadata: { title: 'Reel 12' } };
const realFetch = globalThis.fetch;

/** What the runtime names for each tenant's summaries, by source; ``''`` is a
 * request that names no source. */
const ROUTES: Record<string, Record<string, string>> = {
  [ACME]: { document: 'brief_agent', video: 'summarizer_agent', '': 'summarizer_agent' },
  [BETA]: { document: 'summarizer_agent', '': 'summarizer_agent' },
};

function serverConfig(runtimeUrl: string): ServerConfig {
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

/** Sends the client's ``/ui-api`` requests through the web server to a
 * runtime that names ``ROUTES`` and runs any agent as a summary of the hits
 * it was sent; returns every runtime request seen, each run with the tenant
 * of its key and the hits it carried. */
async function clientOverRuntime(
  lookup: (req: IncomingMessage, res: ServerResponse) => boolean = () => false,
): Promise<string[]> {
  const seen: string[] = [];
  const [route] = withAdmin([ACME, BETA], (req: IncomingMessage, res: ServerResponse, admin: Admin) => {
    const url = new URL(req.url ?? '', 'http://runtime');
    if (req.method === 'GET' && url.pathname === '/agents/route') {
      seen.push(`GET ${req.url}`);
      if (lookup(req, res)) return;
      const tenant = url.searchParams.get('tenant_id') ?? '';
      const agent = ROUTES[tenant]?.[url.searchParams.get('source') ?? ''];
      if (agent) json(res, 200, { form: 'summary', source: url.searchParams.get('source'), agent });
      else json(res, 404, { detail: 'No registered agent serves summary for audio' });
      return;
    }
    const run = url.pathname.match(/^\/ag-ui\/([^/]+)$/);
    if (req.method === 'POST' && run) {
      let body = '';
      req.on('data', (chunk) => (body += chunk));
      req.on('end', () => {
        const hits = (JSON.parse(body) as { forwardedProps: { cogniverse: { search_results: { id: string }[] } } })
          .forwardedProps.cogniverse.search_results;
        seen.push(`POST ${req.url} ${admin.tenantOf(req.headers.authorization)} ${hits.map((hit) => hit.id)}`);
        res.statusCode = 200;
        res.setHeader('content-type', 'text/event-stream');
        const events = [
          { type: 'TEXT_MESSAGE_CONTENT', messageId: 'm', delta: `${run[1]} read ${hits.length} hit.` },
          { type: 'STATE_SNAPSHOT', snapshot: { agent: run[1], result: { key_points: ['Reel 12'] } } },
        ];
        res.end(events.map((event) => `data: ${JSON.stringify(event)}\n\n`).join(''));
      });
      return;
    }
    json(res, 404, {});
  });
  const app = createApp(serverConfig(await runtimeServer(route)), realFetch);
  vi.stubGlobal('fetch', (input: string, init?: RequestInit) => app.request(input, init));
  return seen;
}

let root: Root | undefined;
let host: HTMLElement | undefined;

afterEach(() => {
  act(() => root?.unmount());
  host?.remove();
  root = undefined;
  host = undefined;
  vi.unstubAllGlobals();
});

async function settled(shown: () => boolean): Promise<void> {
  await vi.waitFor(async () => {
    await act(async () => undefined);
    expect(shown()).toBe(true);
  });
}

function render(tenant: string, source: string | undefined, ran: string): HTMLElement {
  (globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;
  host = document.createElement('div');
  document.body.append(host);
  root = createRoot(host);
  act(() =>
    root!.render(<SummarizeResults tenant={tenant} query="reel" hits={[HIT]} source={source} ran={ran} />),
  );
  return host;
}

describe('summaryAgent', () => {
  it("asks the runtime for the tenant's summary agent of the source, and of no source", async () => {
    const seen = await clientOverRuntime();

    expect(await summaryAgent(ACME, 'document')).toBe('brief_agent');
    expect(await summaryAgent(ACME, 'video')).toBe('summarizer_agent');
    expect(await summaryAgent(ACME)).toBe('summarizer_agent');
    expect(await summaryAgent(BETA, 'document')).toBe('summarizer_agent');

    expect(seen).toEqual([
      'GET /agents/route?tenant_id=acme%3Aprod&form=summary&source=document',
      'GET /agents/route?tenant_id=acme%3Aprod&form=summary&source=video',
      'GET /agents/route?tenant_id=acme%3Aprod&form=summary',
      'GET /agents/route?tenant_id=beta%3Adev&form=summary&source=document',
    ]);
  });

  it('fails with the reason when no agent serves the summary, and when the runtime is down', async () => {
    await clientOverRuntime();
    const none = await summaryAgent(ACME, 'audio').catch((e: unknown) => e);
    expect(none).toBeInstanceOf(RuntimeRequestError);
    expect([(none as RuntimeRequestError).status, (none as RuntimeRequestError).message]).toEqual([
      404,
      'No registered agent serves summary for audio',
    ]);

    const app = createApp(serverConfig(await deadUrl()), realFetch);
    vi.stubGlobal('fetch', (input: string, init?: RequestInit) => app.request(input, init));
    const down = await summaryAgent(ACME, 'document').catch((e: unknown) => e);
    expect(down).toBeInstanceOf(RuntimeRequestError);
    expect((down as RuntimeRequestError).status).toBe(502);
  });

  it('names each of two tenants its own agent when both ask at once', async () => {
    await clientOverRuntime();
    const asked = await Promise.all(
      Array.from({ length: 8 }, (_, index) => summaryAgent(index % 2 ? BETA : ACME, 'document')),
    );
    expect(asked).toEqual([
      'brief_agent',
      'summarizer_agent',
      'brief_agent',
      'summarizer_agent',
      'brief_agent',
      'summarizer_agent',
      'brief_agent',
      'summarizer_agent',
    ]);
  });
});

describe('SummarizeResults', () => {
  it("runs the agent the tenant's routes name for the source, with the tenant's key and the hits", async () => {
    const seen = await clientOverRuntime();
    const shown = render(ACME, 'document', 'gateway_agent');
    await settled(() => shown.querySelector('button') !== null);

    expect(shown.querySelector('button')!.textContent).toBe('Summarize results with Brief');
    act(() => shown.querySelector('button')!.click());
    await settled(() => shown.querySelector('li') !== null);

    expect(shown.querySelector('.summary-text')!.textContent).toBe('brief_agent read 1 hit.');
    expect(Array.from(shown.querySelectorAll('li')).map((point) => point.textContent)).toEqual(['Reel 12']);
    expect(seen).toEqual([
      'GET /agents/route?tenant_id=acme%3Aprod&form=summary&source=document',
      'GET /agents/route?tenant_id=acme%3Aprod&form=summary&source=document',
      `POST /ag-ui/brief_agent ${ACME} d1`,
    ]);
  });

  it('asks for the summary agent of no source when the reply names none', async () => {
    const seen = await clientOverRuntime();
    const shown = render(ACME, undefined, 'image_search_agent');
    await settled(() => shown.querySelector('button') !== null);

    expect(shown.querySelector('button')!.textContent).toBe('Summarize results with Summarizer');
    expect(seen).toEqual(['GET /agents/route?tenant_id=acme%3Aprod&form=summary']);
  });

  it('is not offered when the agent is the one the hits came from, or no agent serves the summary', async () => {
    const seen = await clientOverRuntime();
    const own = render(BETA, 'document', 'summarizer_agent');
    await settled(() => seen.length === 1);
    expect(own.innerHTML).toBe('');
    act(() => root!.unmount());
    own.remove();

    const none = render(ACME, 'audio', 'gateway_agent');
    await settled(() => seen.length === 2);
    await act(async () => undefined);
    expect(none.innerHTML).toBe('');
    expect(seen).toEqual([
      'GET /agents/route?tenant_id=beta%3Adev&form=summary&source=document',
      'GET /agents/route?tenant_id=acme%3Aprod&form=summary&source=audio',
    ]);
  });

  it('says why when the runtime cannot name the agent, and offers no summary', async () => {
    await clientOverRuntime((_req, res) => {
      json(res, 503, {
        detail: {
          error: 'config_store_unavailable',
          message: 'The configuration store did not answer; retry.',
          failure: 'ConfigStoreUnavailableError',
        },
      });
      return true;
    });
    const shown = render(ACME, 'document', 'gateway_agent');
    await settled(() => shown.querySelector('[role="alert"]') !== null);

    expect(shown.querySelector('[role="alert"]')!.textContent).toBe(
      'The summary agent could not be read: The configuration store did not answer; retry.',
    );
    expect(shown.querySelector('button')).toBe(null);
  });
});

describe('summarize', () => {
  const run = (tenant: string | undefined, source?: string) =>
    fetch(`/ui-api/summary${source ? `?source=${source}` : ''}`, {
      method: 'POST',
      headers: { 'content-type': 'application/json', ...(tenant ? { 'x-cogniverse-tenant': tenant } : {}) },
      body: JSON.stringify({ forwardedProps: { cogniverse: { search_results: [HIT] } } }),
    });

  it("reads the summary of the agent the tenant's routes name, and of no source", async () => {
    const seen = await clientOverRuntime();
    const updates: object[] = [];
    await summarize(ACME, 'document', 'reel', [HIT], (update) => updates.push(update));
    await summarize(ACME, undefined, 'reel', [HIT], (update) => updates.push(update));

    expect(updates).toEqual([
      { text: 'brief_agent read 1 hit.' },
      { keyPoints: ['Reel 12'] },
      { text: 'summarizer_agent read 1 hit.' },
      { keyPoints: ['Reel 12'] },
    ]);
    expect(seen).toEqual([
      'GET /agents/route?tenant_id=acme%3Aprod&form=summary&source=document',
      `POST /ag-ui/brief_agent ${ACME} d1`,
      'GET /agents/route?tenant_id=acme%3Aprod&form=summary',
      `POST /ag-ui/summarizer_agent ${ACME} d1`,
    ]);
  });

  it('runs no agent when the runtime names none, when no tenant is named, and when the runtime is down', async () => {
    const seen = await clientOverRuntime();
    await expect(summarize(ACME, 'audio', 'reel', [HIT], () => undefined)).rejects.toThrow(
      'No registered agent serves summary for audio',
    );
    const anonymous = await run(undefined, 'document');
    expect([anonymous.status, await anonymous.json()]).toEqual([
      400,
      { error: 'Choose a tenant before talking to an agent.' },
    ]);
    expect(seen).toEqual(['GET /agents/route?tenant_id=acme%3Aprod&form=summary&source=audio']);

    const dead = await deadUrl();
    const app = createApp(serverConfig(dead), realFetch);
    vi.stubGlobal('fetch', (input: string, init?: RequestInit) => app.request(input, init));
    const down = await run(ACME, 'document');
    expect([down.status, await down.json()]).toEqual([
      502,
      { error: `The Cogniverse runtime at ${dead} did not answer (TypeError).` },
    ]);
  });

  it("runs each of two tenants' summaries on its own agent with its own key when both ask at once", async () => {
    const seen = await clientOverRuntime();
    const replies = await Promise.all(
      Array.from({ length: 8 }, (_, index) => run(index % 2 ? BETA : ACME, 'document').then((reply) => reply.text())),
    );

    expect(replies.map((reply) => reply.match(/"delta":"(\w+) read/)![1])).toEqual([
      'brief_agent',
      'summarizer_agent',
      'brief_agent',
      'summarizer_agent',
      'brief_agent',
      'summarizer_agent',
      'brief_agent',
      'summarizer_agent',
    ]);
    expect(seen.filter((line) => line.startsWith('POST')).sort()).toEqual([
      ...Array.from({ length: 4 }, () => `POST /ag-ui/brief_agent ${ACME} d1`),
      ...Array.from({ length: 4 }, () => `POST /ag-ui/summarizer_agent ${BETA} d1`),
    ]);
  });
});
