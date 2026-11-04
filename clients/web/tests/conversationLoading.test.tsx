// @vitest-environment jsdom
import type { IncomingMessage, ServerResponse } from 'node:http';
import { CopilotKitProvider } from '@copilotkit/react-core/v2';
import { StrictMode, type ReactNode } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { AgentWorkspace } from '../src/client/AgentWorkspace';
import { App } from '../src/client/App';
import { noticeRenderer } from '../src/client/Notice';
import { TENANT_HEADER, resetTenant } from '../src/client/tenant';
import { createApp } from '../src/server/app';
import type { ServerConfig } from '../src/server/config';
import { json, runtimeServer, withAdmin } from './fakeRuntime';

const TENANT = 'acme:prod';
const AGENT = 'search_agent';
const realFetch = globalThis.fetch;
const ACTIVITY_RENDERERS = [noticeRenderer];

interface Turn {
  role: 'user' | 'assistant';
  content: string;
}

/** What the runtime answers a thread read with; a thread it was not told about has no turns. */
type ThreadRead = { turns: Turn[] } | { status: number; body: unknown } | 'hang';

/**
 * The runtime behind the web server: the tenant registry and key admin, the
 * agent registry naming ``search_agent``, thread reads answering from
 * ``threads`` and runs of ``search_agent`` answering ``reply to <question>``.
 * A thread read waits until its thread is released, and again once it is held.
 */
async function workspaceRuntime(threads: Record<string, ThreadRead>, threadRestoreTimeoutS = 30) {
  const pending = new Map<string, (() => void)[]>();
  const released = new Set<string>();
  const answered: string[] = [];
  const reads: string[] = [];
  const runs: { threadId: string; messages: [string, unknown][] }[] = [];

  const readThread = (thread: string, res: ServerResponse) => {
    const read = threads[thread] ?? { turns: [] };
    if (read === 'hang') return;
    const answer = () => {
      if ('turns' in read) json(res, 200, { thread_id: thread, state: 'loaded', reason: null, turns: read.turns });
      else json(res, read.status, read.body);
      answered.push(thread);
    };
    if (released.has(thread)) answer();
    else pending.set(thread, [...(pending.get(thread) ?? []), answer]);
  };

  const run = (req: IncomingMessage, res: ServerResponse) => {
    let body = '';
    req.on('data', (chunk) => (body += chunk));
    req.on('end', () => {
      const input = JSON.parse(body) as { threadId: string; runId: string; messages: { role: string; content: unknown }[] };
      runs.push({ threadId: input.threadId, messages: input.messages.map((m) => [m.role, m.content]) });
      const question = input.messages.filter((m) => m.role === 'user').at(-1)?.content;
      const messageId = `reply-${runs.length}`;
      const events = [
        { type: 'RUN_STARTED', threadId: input.threadId, runId: input.runId },
        { type: 'TEXT_MESSAGE_START', messageId, role: 'assistant' },
        { type: 'TEXT_MESSAGE_CONTENT', messageId, delta: `reply to ${String(question)}` },
        { type: 'TEXT_MESSAGE_END', messageId },
        { type: 'RUN_FINISHED', threadId: input.threadId, runId: input.runId },
      ];
      res.writeHead(200, { 'content-type': 'text/event-stream' });
      res.end(events.map((event) => `data: ${JSON.stringify(event)}\n\n`).join(''));
    });
  };

  const [route] = withAdmin([TENANT], (req, res) => {
    const url = req.url ?? '';
    if (req.method === 'GET' && url === '/agents/') return json(res, 200, { count: 1, agents: [AGENT] });
    const thread = url.match(/^\/ag-ui\/threads\/([^/?]+)$/);
    if (req.method === 'GET' && thread) {
      const id = decodeURIComponent(thread[1]);
      reads.push(id);
      return readThread(id, res);
    }
    if (req.method === 'POST' && url === `/ag-ui/${AGENT}`) return run(req, res);
    json(res, 404, {});
  });
  const runtimeUrl = await runtimeServer(route);
  const config: ServerConfig = {
    runtimeUrl,
    port: 4000,
    host: '127.0.0.1',
    clientDir: '/nonexistent',
    harnessKeyTtlS: 3600,
    runtimeBodyTimeoutS: 300,
    threadRestoreTimeoutS,
  };
  const app = createApp(config, realFetch);
  vi.stubGlobal('fetch', (input: RequestInfo | URL, init?: RequestInit) => app.request(input, init));
  return {
    runtimeUrl,
    /** Every thread read the runtime received, in arrival order. */
    reads,
    /** Every thread whose read the runtime answered, in order. */
    answered,
    /** Each run the runtime served: its thread and the messages it was sent. */
    runs,
    /** Lets ``thread``'s reads answer, the waiting ones included. */
    release(thread: string) {
      released.add(thread);
      for (const answer of pending.get(thread) ?? []) answer();
      pending.delete(thread);
    },
    /** Makes ``thread``'s next reads wait for a release again. */
    hold(thread: string) {
      released.delete(thread);
    },
  };
}

let root: Root | undefined;
let observer: MutationObserver | undefined;
/** Each text the conversation header showed after the tenant, in order, once per change. */
let shown: string[] = [];

function mount(element: ReactNode): Root {
  const container = document.createElement('div');
  document.body.appendChild(container);
  shown = [];
  observer = new MutationObserver(() => {
    const text = header()?.replace(`${TENANT} · `, '');
    if (text !== undefined && text !== shown.at(-1)) shown.push(text);
  });
  observer.observe(container, { subtree: true, childList: true, characterData: true });
  root = createRoot(container);
  root.render(element);
  return root;
}

/** The page as main.tsx renders it, opened at ``hash``. */
function openPage(hash: string) {
  window.location.hash = hash;
  mount(
    <StrictMode>
      <App />
    </StrictMode>,
  );
}

const header = () => document.querySelector('[aria-label="Conversation"]')?.textContent;
const textarea = () => document.querySelector<HTMLTextAreaElement>('[data-testid="copilot-chat-textarea"]');
const sendButton = () => document.querySelector<HTMLButtonElement>('[data-testid="copilot-send-button"]');
const notices = () => [...document.querySelectorAll('.run-notice')].map((notice) => notice.outerHTML);
/** The conversation as shown: each message's id and text, in order. */
const transcript = () =>
  [...document.querySelectorAll('[data-message-id]')].map((message) => [
    message.getAttribute('data-message-id'),
    message.textContent,
  ]);

/** Types ``text`` into the chat input and presses Enter. */
function send(text: string) {
  const input = textarea()!;
  Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype, 'value')!.set!.call(input, text);
  input.dispatchEvent(new Event('input', { bubbles: true }));
  input.dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', bubbles: true, cancelable: true }));
}

/** Tries every way of sending ``text``: Enter, then the send button. */
function trySend(text: string) {
  send(text);
  sendButton()!.click();
}

const until = (assertion: () => void, timeout = 5000) => vi.waitFor(assertion, { timeout, interval: 10 });

/** Gives a late event time to reach the page before asserting it changed nothing. */
const settle = () => new Promise((resolve) => setTimeout(resolve, 200));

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
  observer?.disconnect();
  root?.unmount();
  root = undefined;
  document.body.innerHTML = '';
  vi.unstubAllGlobals();
});

const OLD_TURNS: Turn[] = [
  { role: 'user', content: 'old question' },
  { role: 'assistant', content: 'old answer' },
];

describe('opening a stored conversation', { timeout: 20000 }, () => {
  it('says it is loading and refuses a message until the history is restored, then sends after it', async () => {
    const runtime = await workspaceRuntime({ 't-old': { turns: OLD_TURNS } });
    localStorage.setItem(`cogniverse.thread.${TENANT}/${AGENT}`, 't-old');
    openPage(`#/agents/${AGENT}`);

    await until(() => expect(runtime.reads).toEqual(['t-old']));
    expect(header()).toBe(`${TENANT} · loading conversation`);
    expect(textarea()!.disabled).toBe(true);
    trySend('too early');
    await settle();
    expect(runtime.runs).toEqual([]);
    expect(header()).toBe(`${TENANT} · loading conversation`);

    runtime.release('t-old');
    await until(() => expect(header()).toBe(`${TENANT} · 2 messages`));
    expect(textarea()!.disabled).toBe(false);
    expect(runtime.runs).toEqual([]);
    await until(() =>
      expect(transcript()).toEqual([
        ['t-old:0', 'old question'],
        ['t-old:1', 'old answer'],
      ]),
    );

    send('new question');
    await until(() => expect(header()).toBe(`${TENANT} · 4 messages`));
    expect(runtime.runs).toEqual([
      {
        threadId: 't-old',
        messages: [
          ['user', 'old question'],
          ['assistant', 'old answer'],
          ['user', 'new question'],
        ],
      },
    ]);
    await until(() =>
      expect(transcript().map(([, text]) => text)).toEqual([
        'old question',
        'old answer',
        'new question',
        'reply to new question',
      ]),
    );
    expect(shown).toEqual(['loading conversation', '2 messages', '3 messages', '4 messages']);
  });

  it('ends loading for a thread the runtime has no history for', async () => {
    const runtime = await workspaceRuntime({});
    openPage(`#/agents/${AGENT}/t-new`);

    await until(() => expect(runtime.reads).toEqual(['t-new']));
    expect(header()).toBe(`${TENANT} · loading conversation`);
    expect(textarea()!.disabled).toBe(true);

    runtime.release('t-new');
    await until(() => expect(header()).toBe(`${TENANT} · 0 messages`));
    expect(textarea()!.disabled).toBe(false);
    expect(notices()).toEqual([]);
    expect(shown).toEqual(['loading conversation', '0 messages']);
  });
});

describe('a conversation whose history cannot be restored', { timeout: 20000 }, () => {
  it('ends loading with the reason when the runtime fails the read, and sends afterwards', async () => {
    const runtime = await workspaceRuntime({
      't-broken': {
        status: 500,
        body: { error: { message: 'The conversation store is unavailable (HTTPError).', code: 'service_unavailable' } },
      },
    });
    openPage(`#/agents/${AGENT}/t-broken`);

    await until(() => expect(runtime.reads).toEqual(['t-broken']));
    expect(header()).toBe(`${TENANT} · loading conversation`);
    runtime.release('t-broken');

    await until(() =>
      expect(notices()).toEqual([
        '<p class="run-notice error" role="alert">The run failed: This conversation could not be restored: ' +
          'The conversation store is unavailable (HTTPError).</p>',
      ]),
    );
    expect(header()).toBe(`${TENANT} · 0 messages`);
    expect(textarea()!.disabled).toBe(false);

    send('anyone there?');
    await until(() => expect(header()).toBe(`${TENANT} · 2 messages`));
    expect(runtime.runs).toEqual([{ threadId: 't-broken', messages: [['user', 'anyone there?']] }]);
    expect(shown).toEqual(['loading conversation', '0 messages', '1 message', '2 messages']);
  });

  it('ends loading with the reason when the runtime does not answer the read in time', async () => {
    const runtime = await workspaceRuntime({ 't-hung': 'hang' }, 1);
    openPage(`#/agents/${AGENT}/t-hung`);

    await until(() => expect(runtime.reads).toEqual(['t-hung']));
    expect(header()).toBe(`${TENANT} · loading conversation`);

    await until(
      () =>
        expect(notices()).toEqual([
          '<p class="run-notice error" role="alert">The run failed: This conversation could not be restored: ' +
            `The Cogniverse runtime at ${runtime.runtimeUrl} did not answer (TimeoutError).</p>`,
        ]),
      5000,
    );
    expect(header()).toBe(`${TENANT} · 0 messages`);
    expect(textarea()!.disabled).toBe(false);
    expect(shown).toEqual(['loading conversation', '0 messages']);
  });
});

/** The workspace on its own, on ``threadId``, as the page renders it. */
const workspace = (threadId: string, runtimeUrl = '/ui-api/copilotkit') => (
  <CopilotKitProvider runtimeUrl={runtimeUrl} headers={{ [TENANT_HEADER]: TENANT }} renderActivityMessages={ACTIVITY_RENDERERS}>
    <AgentWorkspace tenant={TENANT} agentName={AGENT} threadId={threadId} onNewThread={() => undefined} />
  </CopilotKitProvider>
);

describe('switching conversation', { timeout: 20000 }, () => {
  it('loads the new thread, whatever the old thread restore does after the switch', async () => {
    const runtime = await workspaceRuntime({ 't-a': { turns: OLD_TURNS } });
    openPage(`#/agents/${AGENT}/t-a`);
    await until(() => expect(runtime.reads).toEqual(['t-a']));
    expect(header()).toBe(`${TENANT} · loading conversation`);

    [...document.querySelectorAll('button')].find((button) => button.textContent === 'New conversation')!.click();
    const fresh = await vi.waitFor(
      () => {
        const thread = decodeURIComponent(window.location.hash.split('/')[3] ?? '');
        expect(runtime.reads).toEqual(['t-a', thread]);
        return thread;
      },
      { timeout: 5000, interval: 10 },
    );
    expect(header()).toBe(`${TENANT} · loading conversation`);

    runtime.release('t-a');
    await until(() => expect(runtime.answered).toEqual(['t-a']));
    await settle();
    expect(header()).toBe(`${TENANT} · loading conversation`);
    expect(textarea()!.disabled).toBe(true);

    runtime.release(fresh);
    await until(() => expect(header()).toBe(`${TENANT} · 0 messages`));
    expect(textarea()!.disabled).toBe(false);
    expect(transcript()).toEqual([]);
    expect(shown).toEqual(['loading conversation', '0 messages']);
  });

  it("re-enters loading when the workspace's thread changes, and an old thread's late restore does not end it", async () => {
    const runtime = await workspaceRuntime({ 't-a': { turns: OLD_TURNS }, 't-c': { turns: [OLD_TURNS[0]] } });
    runtime.release('t-a');
    const page = mount(workspace('t-a'));
    await until(() => expect(header()).toBe(`${TENANT} · 2 messages`));

    page.render(workspace('t-b'));
    await until(() => expect(runtime.reads).toEqual(['t-a', 't-b']));
    expect(header()).toBe(`${TENANT} · loading conversation`);
    expect(textarea()!.disabled).toBe(true);

    page.render(workspace('t-c'));
    await until(() => expect(runtime.reads).toEqual(['t-a', 't-b', 't-c']));
    runtime.release('t-b');
    await until(() => expect(runtime.answered).toEqual(['t-a', 't-b']));
    await settle();
    expect(header()).toBe(`${TENANT} · loading conversation`);
    expect(textarea()!.disabled).toBe(true);

    runtime.release('t-c');
    await until(() => expect(header()).toBe(`${TENANT} · 1 message`));
    expect(textarea()!.disabled).toBe(false);
    await until(() => expect(transcript()).toEqual([['t-c:0', 'old question']]));
    expect(shown).toEqual(['loading conversation', '2 messages', 'loading conversation', '1 message']);
  });

  it('keeps loading a thread opened again while its first restore, cut short by a switch, is let through', async () => {
    const runtime = await workspaceRuntime({ 't-a': { turns: OLD_TURNS } });
    const page = mount(workspace('t-a'));
    await until(() => expect(runtime.reads).toEqual(['t-a']));

    page.render(workspace('t-b'));
    await until(() => expect(runtime.reads).toEqual(['t-a', 't-b']));
    page.render(workspace('t-a'));
    await until(() => expect(runtime.reads).toEqual(['t-a', 't-b', 't-a']));
    await settle();
    expect(header()).toBe(`${TENANT} · loading conversation`);
    expect(textarea()!.disabled).toBe(true);

    runtime.release('t-a');
    await until(() => expect(header()).toBe(`${TENANT} · 2 messages`));
    expect(textarea()!.disabled).toBe(false);
    expect(shown).toEqual(['loading conversation', '2 messages']);
  });

  it('loads again when the chat reconnects through another agent', async () => {
    const runtime = await workspaceRuntime({ 't-a': { turns: OLD_TURNS } });
    runtime.release('t-a');
    const page = mount(workspace('t-a'));
    await until(() => expect(header()).toBe(`${TENANT} · 2 messages`));

    runtime.hold('t-a');
    page.render(workspace('t-a', `${window.location.origin}/ui-api/copilotkit`));
    await until(() => expect(runtime.reads).toEqual(['t-a', 't-a']));
    await settle();
    expect(header()).toBe(`${TENANT} · loading conversation`);
    expect(textarea()!.disabled).toBe(true);

    runtime.release('t-a');
    await until(() => expect(header()).toBe(`${TENANT} · 2 messages`));
    expect(textarea()!.disabled).toBe(false);
    expect(shown).toEqual(['loading conversation', '2 messages', 'loading conversation', '2 messages']);
  });
});
