// @vitest-environment jsdom
import type { ServerResponse } from 'node:http';
import { createRoot, type Root } from 'react-dom/client';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { answerAfter, programAfter, reportAfter, type Program, type ReportPart } from '../src/client/AgentWorkspace';
import { App } from '../src/client/App';
import { resetTenant } from '../src/client/tenant';
import { createApp } from '../src/server/app';
import { json, runtimeServer, withAdmin } from './fakeRuntime';

const TENANT = 'acme:prod';
const AGENT = 'gateway_agent';
const realFetch = globalThis.fetch;

const PORT = { text: 'The notes give port 8090.', cites: [1] };
const CODE = { text: 'The code binds it too.', cites: [1, 2] };

const PARTS: ReportPart[] = [
  { kind: 'summary', text: 'The server uses port 8090.' },
  { kind: 'finding', text: 'The notes name the port.' },
  { kind: 'finding', text: 'The code binds it.' },
  { kind: 'recommendation', text: 'Open it in the firewall.' },
];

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
  report: [...document.querySelectorAll('[aria-label="Report being written"] :is(p, h4, li)')].map(
    (line) => line.textContent,
  ),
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
        report: [],
        status: "Found 1 results for 'which port'",
        messages: ['which port'],
      }),
    );

    runtime.reply({ phase: 'answer_sentence', message: PORT.text, round: 1, index: 0, sentence: PORT, sources: [] });
    await until(() =>
      expect(page()).toEqual({
        hits: ['Port notes'],
        answer: 'The notes give port 8090. [1]',
        report: [],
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
        report: [],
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
        report: [],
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
        report: [],
        status: 'Answer withdrawn: no answer within 30 s',
        messages: ['which port'],
      }),
    );
    runtime.finish('Found 1 results');
    await until(() => expect(page().messages).toEqual(['which port', 'Found 1 results']));
  });

  it('shows a report growing under its headings, takes a withdrawn one off, and ends on the reply', async () => {
    const runtime = await gatewayRuntime();
    await open();
    ask('which port');
    await until(() => expect(runtime.forwarded.length).toBe(1));
    const write = (...parts: ReportPart[]) =>
      parts.forEach((part, index) =>
        runtime.reply({ phase: 'report_part', message: part.text, round: 1, index, part }),
      );
    runtime.reply({ phase: 'results', message: 'Found 1 results', round: 1, replaces: null });
    runtime.hits('Port notes');
    write(PARTS[0], PARTS[1]);
    await until(() =>
      expect(page()).toEqual({
        hits: ['Port notes'],
        answer: undefined,
        report: ['The server uses port 8090.', 'Key findings', 'The notes name the port.'],
        status: 'Writing the report',
        messages: ['which port'],
      }),
    );

    runtime.reply({
      phase: 'answer_withdrawn',
      message: 'Report withdrawn: the model stopped',
      round: 1,
      reason: 'the model stopped',
      restores: null,
    });
    await until(() => expect(page().status).toBe('Report withdrawn: the model stopped'));
    expect([page().report, page().hits]).toEqual([[], ['Port notes']]);

    write(...PARTS);
    await until(() =>
      expect(page().report).toEqual([
        'The server uses port 8090.',
        'Key findings',
        'The notes name the port.',
        'The code binds it.',
        'Recommendations',
        'Open it in the firewall.',
      ]),
    );

    runtime.finish('The server uses port 8090.');
    await until(() =>
      expect(page()).toEqual({
        hits: ['Port notes'],
        answer: undefined,
        report: [],
        status: undefined,
        messages: ['which port', 'The server uses port 8090.'],
      }),
    );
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

/** One step of a coding step's program, as the runtime sends it. */
const program = (attempt: number, state: string, index = 0, lines: string[] = [], reason = '') => ({
  phase: 'program',
  message: `program ${state}`,
  attempt,
  state,
  index,
  lines,
  reason,
});

/** The program on the page: its label and its text. */
const shownProgram = () => {
  const figure = document.querySelector('.progress-detail [aria-label="Program"]');
  return figure && [figure.querySelector('figcaption')?.textContent, figure.querySelector('pre')?.textContent];
};

describe('a program being written', { timeout: 20000 }, () => {
  const WRITING = 'Program being written, not run or checked yet';

  it('grows beside the answer, is replaced by the next attempt, says when it was checked, and ends on the reply', async () => {
    const runtime = await gatewayRuntime();
    await open();
    ask('print the port');
    await until(() => expect(runtime.forwarded.length).toBe(1));
    expect(shownProgram()).toBe(null);

    runtime.reply({ phase: 'results', message: 'Found 1 results', round: 1, replaces: null });
    runtime.hits('Port notes');
    runtime.reply(program(1, 'writing', 0, ['port = 8090']));
    await until(() => expect(shownProgram()).toEqual([WRITING, 'port = 8090']));
    runtime.reply({ phase: 'answer_sentence', message: PORT.text, round: 1, index: 0, sentence: PORT, sources: [] });
    runtime.reply(program(1, 'writing', 1, ['', 'print(ports)']));
    await until(() => expect(shownProgram()).toEqual([WRITING, 'port = 8090\n\nprint(ports)']));
    expect(page().answer).toBe('The notes give port 8090. [1]');

    runtime.reply({ phase: 'results', message: 'Found 2 results', round: 2, replaces: 1 });
    runtime.hits('Port notes', 'serve()');
    runtime.reply(program(1, 'running'));
    await until(() =>
      expect(shownProgram()).toEqual(['Program being run, not checked yet', 'port = 8090\n\nprint(ports)']),
    );
    expect(page()).toEqual({
      hits: ['Port notes', 'serve()'],
      answer: undefined,
      report: [],
      status: 'program running',
      messages: ['print the port'],
    });

    runtime.reply(program(1, 'failed'));
    await until(() =>
      expect(shownProgram()).toEqual(['Program that did not pass its check', 'port = 8090\n\nprint(ports)']),
    );
    runtime.reply(program(2, 'writing', 0, ['print(8090)']));
    await until(() => expect(shownProgram()).toEqual([WRITING, 'print(8090)']));
    runtime.reply(program(2, 'running'));
    runtime.reply(program(2, 'passed'));
    await until(() => expect(shownProgram()).toEqual(['Program, run and checked', 'print(8090)']));

    runtime.finish('port.py: print(8090)');
    await until(() => expect(page().messages).toEqual(['print the port', 'port.py: print(8090)']));
    expect(shownProgram()).toBe(null);
    expect(document.body.textContent!.split('print(8090)').length - 1).toBe(1);
  });

  it('is taken off the page when it is withdrawn, and the hits stay', async () => {
    const runtime = await gatewayRuntime();
    await open();
    ask('print the port');
    await until(() => expect(runtime.forwarded.length).toBe(1));
    runtime.reply({ phase: 'results', message: 'Found 1 results', round: 1, replaces: null });
    runtime.hits('Port notes');
    runtime.reply(program(1, 'writing', 0, ['port = 8090']));
    await until(() => expect(shownProgram()).toEqual([WRITING, 'port = 8090']));

    runtime.reply({ ...program(1, 'withdrawn', 0, [], 'cut off'), message: 'Program withdrawn: cut off' });
    await until(() => expect(shownProgram()).toBe(null));
    expect([page().status, page().hits]).toEqual(['Program withdrawn: cut off', ['Port notes']]);
    runtime.finish('Found 1 results');
    await until(() => expect(page().messages).toEqual(['print the port', 'Found 1 results']));
  });
});

describe('programAfter', () => {
  it('follows one attempt, starts over on the next, and is left alone by every other step', () => {
    const one = programAfter(undefined, program(1, 'writing', 0, ['a = 1', 'b = 2']));
    expect(one).toEqual({ attempt: 1, state: 'writing', lines: ['a = 1', 'b = 2'] } satisfies Program);
    expect(programAfter(one, program(1, 'writing', 1, ['b = 3', 'c = 4']))).toEqual({
      attempt: 1,
      state: 'writing',
      lines: ['a = 1', 'b = 3', 'c = 4'],
    });
    expect(programAfter(one, program(1, 'passed'))).toEqual({ ...one, state: 'passed' });
    expect(programAfter(one, program(2, 'writing', 0, ['z = 1']))).toEqual({
      attempt: 2,
      state: 'writing',
      lines: ['z = 1'],
    });
    for (const phase of ['results', 'answer_sentence', 'searching_again', 'answer_withdrawn'])
      expect(programAfter(one, { phase })).toEqual(one);
    expect(programAfter(one, program(1, 'withdrawn'))).toBe(undefined);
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

describe('reportAfter', () => {
  it('adds a part, keeps the report through other steps, and clears it on hits or a withdrawal', () => {
    const one = reportAfter([], { phase: 'report_part', part: PARTS[0] });
    expect(one).toEqual([PARTS[0]]);
    expect(reportAfter(one, { phase: 'report_part', part: PARTS[1] })).toEqual([PARTS[0], PARTS[1]]);
    expect(reportAfter(one, { phase: 'searching_again' })).toEqual(one);
    expect(reportAfter(one, { phase: 'results' })).toEqual([]);
    expect(reportAfter(one, { phase: 'answer_withdrawn' })).toEqual([]);
  });
});
