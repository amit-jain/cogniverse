import { renderToStaticMarkup } from 'react-dom/server';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { createApp } from '../src/server/app';
import type { ServerConfig } from '../src/server/config';
import { messageOf } from '../src/client/ops/common';
import {
  NamespaceForm,
  listMemories,
  loadNamespaceSuggestions,
  memoryHealth,
  memoryStats,
} from '../src/client/ops/MemoryView';
import { json, runtimeServer, withAdmin } from './fakeRuntime';

const TENANT = 'acme:prod';
const realFetch = globalThis.fetch;

/** Sends the client's ``/ui-api`` requests through the web server to a fake
 * runtime answering with ``handler``; returns every runtime request seen. */
async function clientOver(
  handler: Parameters<typeof withAdmin>[1],
): Promise<string[]> {
  const seen: string[] = [];
  const [route] = withAdmin([TENANT], (req, res, admin) => {
    seen.push(`${req.method} ${req.url}`);
    handler!(req, res, admin);
  });
  const url = await runtimeServer(route);
  const config: ServerConfig = {
    runtimeUrl: url,
    port: 4000,
    host: '127.0.0.1',
    clientDir: '/nonexistent',
    harnessKeyTtlS: 3600,
    runtimeBodyTimeoutS: 300,
    threadRestoreTimeoutS: 30,
  };
  const app = createApp(config, realFetch);
  vi.stubGlobal('fetch', (input: string, init?: RequestInit) => app.request(input, init));
  return seen;
}

const TWO_AGENTS = { count: 2, agents: ['search_agent', 'summarizer_agent'] };

describe('namespace suggestions', () => {
  afterEach(() => vi.unstubAllGlobals());

  it("offers the user's memories, then each listed agent's namespace and strategy namespace in the runtime's order", async () => {
    const seen = await clientOver((_req, res) => json(res, 200, TWO_AGENTS));
    const suggestions = await loadNamespaceSuggestions();
    expect(suggestions).toEqual([
      '_user_memories',
      'search_agent',
      '_strategy_store_search_agent',
      'summarizer_agent',
      '_strategy_store_summarizer_agent',
    ]);
    expect(seen).toEqual(['GET /agents/']);
    expect(
      renderToStaticMarkup(<NamespaceForm namespace="_user_memories" suggestions={{ data: suggestions }} onChoose={() => {}} />),
    ).toBe(
      '<section class="panel" aria-label="Namespace"><header class="panel-head"><h2>Namespace</h2></header>' +
        '<form class="inline-form" aria-label="Choose namespace"><label>Namespace' +
        '<input required="" list="memory-namespaces" value="_user_memories"/>' +
        '<datalist id="memory-namespaces">' +
        '<option value="_user_memories"></option>' +
        '<option value="search_agent"></option>' +
        '<option value="_strategy_store_search_agent"></option>' +
        '<option value="summarizer_agent"></option>' +
        '<option value="_strategy_store_summarizer_agent"></option>' +
        '</datalist></label><button type="submit">Show</button></form></section>',
    );
  });

  it('reads exactly the chosen strategy namespace', async () => {
    const seen = await clientOver((req, res) => {
      if (req.url === '/agents/') return json(res, 200, TWO_AGENTS);
      if (req.url?.includes('/stats'))
        return json(res, 200, {
          agent_name: '_strategy_store_summarizer_agent',
          user_id: TENANT,
          total: 1,
          archived: 0,
          writable: false,
        });
      if (req.url?.includes('/health')) return json(res, 200, { healthy: true, problem: null });
      return json(res, 200, { memories: [] });
    });
    const chosen = (await loadNamespaceSuggestions())[4];
    await memoryStats(TENANT, chosen);
    await memoryHealth(TENANT, chosen);
    await listMemories(TENANT, chosen, '', 20);
    expect(seen).toEqual([
      'GET /agents/',
      'GET /admin/tenant/acme%3Aprod/memories/stats?agent_name=_strategy_store_summarizer_agent',
      'GET /admin/tenant/acme%3Aprod/memories/health?agent_name=_strategy_store_summarizer_agent',
      'GET /admin/tenant/acme%3Aprod/memories?agent_name=_strategy_store_summarizer_agent&limit=20',
    ]);
  });

  it('says the agent list could not be read and offers no suggestions', async () => {
    await clientOver((_req, res) =>
      json(res, 503, {
        detail: {
          error: 'agent_registry_unavailable',
          message: 'The shared agent registry did not answer; retry.',
          failure: 'AgentRegistryUnavailableError',
        },
      }),
    );
    const error = await loadNamespaceSuggestions().then(
      () => 'loaded',
      (e: unknown) => messageOf(e),
    );
    expect(error).toBe(
      'No namespace suggestions: the agent list could not be read: The shared agent registry did not answer; retry.',
    );
    expect(
      renderToStaticMarkup(<NamespaceForm namespace="_user_memories" suggestions={{ error }} onChoose={() => {}} />),
    ).toBe(
      '<section class="panel" aria-label="Namespace"><header class="panel-head"><h2>Namespace</h2></header>' +
        '<form class="inline-form" aria-label="Choose namespace"><label>Namespace' +
        '<input required="" value="_user_memories"/></label><button type="submit">Show</button>' +
        '<p class="alert error" role="alert">No namespace suggestions: the agent list could not be read: ' +
        'The shared agent registry did not answer; retry.</p></form></section>',
    );
  });
});
