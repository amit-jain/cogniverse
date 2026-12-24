// @vitest-environment jsdom
import type { ServerResponse } from 'node:http';
import { createRoot, type Root } from 'react-dom/client';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { answerAfter } from '../src/client/AgentWorkspace';
import { App } from '../src/client/App';
import { resetTenant } from '../src/client/tenant';
import { createApp } from '../src/server/app';
import { json, runtimeServer, withAdmin } from './fakeRuntime';

const TENANT = 'acme:prod';
const AGENT = 'gateway_agent';
const realFetch = globalThis.fetch;

const PORT = { text: 'The notes give port 8090.', cites: [1] };
const CODE = { text: 'The code binds it too.', cites: [1, 2] };

const hit = (title: string) => ({ document_id: title, title, content_preview: `about ${title}`, score: 0.8 });

/** A runtime serving the gateway whose one run sends what the test writes. */
async function gatewayRuntime() {
  let stream: ServerResponse | undefined;
  const forwarded: unknown[] = [];
  const [route] = withAdmin([TENANT], (req, res) => {
    const url = req.url ?? '';
    if (req.method === 'GET' && url === '/agents/') return json(res, 200, { count: 1, agents: [AGENT] });
    if (req.method === 'GET' && url.startsWith('/ag-ui/threads/'))
      return json(res, 200, { thread_id: 't-1', state: 'loaded', reason: null, turns: [] });
    if (req.method === 'POST' && url === `/ag-ui/${AGENT}`) {
      let body = '';
      req.on('data', (chunk) => (body += chunk));
      req.on('end', () => {
        const input = JSON.parse(body) as { threadId: string; runId: string; forwardedProps: { cogniverse?: unknown } };
        forwarded.push(input.forwardedProps.cogniverse);
        res.writeHead(200, { 'content-type': 'text/event-stream' });
        stream = res;
        ids = { threadId: input.threadId, runId: input.runId };
        emit({ type: 'RUN_STARTED', ...ids });
      });
      return;
    }
    json(res, 404, {});
  });
  let ids = { threadId: '', runId: '' };
  const emit = (...events: Record<string, unknown>[]) => {
    for (const event of events) stream!.write(`data: ${JSON.stringify(event)}\n\n`);
  };
  const app = createApp(
    {
      runtimeUrl: await runtimeServer(route),
      port: 4000,
      host: '127.0.0.1',
      clientDir: '/nonexistent',
      harnessKeyTtlS: 3600,
      runtimeBodyTimeoutS: 300,
      threadRestoreTimeoutS: 30,
    },
    realFetch,
  );
  vi.stubGlobal('fetch', (input: RequestInfo | URL, init?: RequestInit) => app.request(input, init));
  return {
    /** The run parameters each run carried. */
    forwarded,
    emit,
    reply: (value: Record<string, unknown>) => emit({ type: 'CUSTOM', name: 'cogniverse.reply', value }),
    hits: (...titles: string[]) =>
      emit({
        type: 'STATE_SNAPSHOT',
        snapshot: { agent: AGENT, tenant_id: TENANT, result: { results: titles.map(hit) } },
      }),
    finish(text: string) {
      emit(
        { type: 'TEXT_MESSAGE_START', messageId: 'reply-1', role: 'assistant' },
        { type: 'TEXT_MESSAGE_CONTENT', messageId: 'reply-1', delta: text },
        { type: 'TEXT_MESSAGE_END', messageId: 'reply-1' },
        { type: 'RUN_FINISHED', ...ids },
      );
      stream!.end();
    },
  };
}

let root: Root | undefined;
const until = (assertion: () => void) => vi.waitFor(assertion, { timeout: 5000, interval: 10 });
const textarea = () => document.querySelector<HTMLTextAreaElement>('[data-testid="copilot-chat-textarea"]');
/** The page as a person sees it: the titles of the hits, the sentences of the
 * answer being written, what the run is doing, and the conversation. */
const page = () => ({
  hits: [...document.querySelectorAll('.result-title')].map((title) => title.textContent),
  answer: document.querySelector('[aria-label="Answer being written"]')?.textContent,
  status: document.querySelector('.workspace-header .status')?.textContent,
  messages: [...document.querySelectorAll('[data-message-id]')].map((message) => message.textContent),
});

function change(element: HTMLElement, prototype: object, value: string, event: string) {
  Object.getOwnPropertyDescriptor(prototype, 'value')!.set!.call(element, value);
  element.dispatchEvent(new Event(event, { bubbles: true }));
}

async function open() {
  window.location.hash = `#/agents/${AGENT}/t-1`;
  const container = document.createElement('div');
  document.body.appendChild(container);
  root = createRoot(container);
  root.render(<App />);
  await until(() => expect(textarea()?.disabled).toBe(false));
}

function ask(text: string) {
  change(textarea()!, HTMLTextAreaElement.prototype, text, 'input');
  textarea()!.dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', bubbles: true, cancelable: true }));
}

beforeEach(() => {
  vi.stubGlobal(
    'ResizeObserver',
    class {
      observe() {}
      unobserve() {}
      disconnect() {}
    },
  );
  localStorage.clear();
  localStorage.setItem('cogniverse.tenant', TENANT);
  resetTenant(TENANT);
});

afterEach(() => {
  root?.unmount();
  root = undefined;
  document.body.innerHTML = '';
  vi.unstubAllGlobals();
});

describe('a gateway run being answered', { timeout: 20000 }, () => {
  it('shows the hits, then the answer growing, replaces both on another round, and ends on the reply', async () => {
    const runtime = await gatewayRuntime();
    await open();
    ask('which port');
    await until(() => expect(runtime.forwarded).toEqual([{ top_k: 10, answer: 'auto' }]));

    runtime.reply({ phase: 'results', message: "Found 1 results for 'which port'", round: 1, replaces: null });
    runtime.hits('Port notes');
    await until(() =>
      expect(page()).toEqual({
        hits: ['Port notes'],
        answer: undefined,
        status: "Found 1 results for 'which port'",
        messages: ['which port'],
      }),
    );

    runtime.reply({ phase: 'answer_sentence', message: PORT.text, round: 1, index: 0, sentence: PORT, sources: [] });
    await until(() =>
      expect(page()).toEqual({
        hits: ['Port notes'],
        answer: 'The notes give port 8090. [1]',
        status: 'Writing the answer',
        messages: ['which port'],
      }),
    );

    runtime.reply({ phase: 'searching_again', message: 'Searching again for: the code', round: 2, missing: 'the code' });
    await until(() => expect(page().status).toBe('Searching again for: the code'));
    expect(page().answer).toBe('The notes give port 8090. [1]');

    runtime.reply({ phase: 'results', message: "Found 2 results for 'which port'", round: 2, replaces: 1 });
    runtime.hits('Port notes', 'serve()');
    runtime.reply({ phase: 'answer_sentence', message: CODE.text, round: 2, index: 0, sentence: CODE, sources: [] });
    await until(() =>
      expect(page()).toEqual({
        hits: ['Port notes', 'serve()'],
        answer: 'The code binds it too. [1][2]',
        status: 'Writing the answer',
        messages: ['which port'],
      }),
    );

    runtime.hits('Port notes', 'serve()');
    runtime.finish('The code binds it too. [1][2]');
    await until(() =>
      expect(page()).toEqual({
        hits: ['Port notes', 'serve()'],
        answer: undefined,
        status: undefined,
        messages: ['which port', 'The code binds it too. [1][2]'],
      }),
    );
  });

  it('takes a withdrawn answer off the page and keeps the hits', async () => {
    const runtime = await gatewayRuntime();
    await open();
    ask('which port');
    await until(() => expect(runtime.forwarded.length).toBe(1));
    runtime.reply({ phase: 'results', message: 'Found 1 results', round: 1, replaces: null });
    runtime.hits('Port notes');
    runtime.reply({ phase: 'answer_sentence', message: PORT.text, round: 1, index: 0, sentence: PORT, sources: [] });
    await until(() => expect(page().answer).toBe('The notes give port 8090. [1]'));

    runtime.reply({
      phase: 'answer_withdrawn',
      message: 'Answer withdrawn: no answer within 30 s',
      round: 1,
      reason: 'no answer within 30 s',
      restores: null,
    });
    await until(() =>
      expect(page()).toEqual({
        hits: ['Port notes'],
        answer: undefined,
        status: 'Answer withdrawn: no answer within 30 s',
        messages: ['which port'],
      }),
    );
    runtime.finish('Found 1 results');
    await until(() => expect(page().messages).toEqual(['which port', 'Found 1 results']));
  });

  it('sends the answer setting chosen in the session bar, and remembers it', async () => {
    const runtime = await gatewayRuntime();
    await open();
    const select = document.querySelector<HTMLSelectElement>('.session-bar select')!;
    expect([...select.options].map((option) => [option.value, option.textContent])).toEqual([
      ['auto', 'When asked for'],
      ['always', 'Always'],
      ['never', 'Never, results only'],
    ]);
    change(select, HTMLSelectElement.prototype, 'never', 'change');
    await until(() =>
      expect(JSON.parse(localStorage.getItem('cogniverse.search-settings')!)).toEqual({
        topK: 10,
        minScore: 0,
        answer: 'never',
      }),
    );
    ask('which port');
    await until(() => expect(runtime.forwarded).toEqual([{ top_k: 10, answer: 'never' }]));
    runtime.finish('Found 1 results');
    await until(() => expect(page().messages).toEqual(['which port', 'Found 1 results']));
  });
});

describe('answerAfter', () => {
  it('adds a sentence, keeps the answer while searching again, and clears it on hits or a withdrawal', () => {
    const one = answerAfter([], { phase: 'answer_sentence', sentence: PORT });
    expect(one).toEqual(['The notes give port 8090. [1]']);
    expect(answerAfter(one, { phase: 'answer_sentence', sentence: CODE })).toEqual([
      'The notes give port 8090. [1]',
      'The code binds it too. [1][2]',
    ]);
    expect(answerAfter(one, { phase: 'searching_again' })).toEqual(one);
    expect(answerAfter(one, { phase: 'results' })).toEqual([]);
    expect(answerAfter(one, { phase: 'answer_withdrawn' })).toEqual([]);
  });
});
