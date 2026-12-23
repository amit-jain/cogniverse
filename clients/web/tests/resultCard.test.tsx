// @vitest-environment jsdom
import { act } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { ResultPanel } from '../src/client/ResultCards';

const HASH = '7a3f548576b6e9070d4604e883c6a98c78e22c2862a21af70d57e887457f047d';
const DOCUMENT_ID = `id:content:video_embeddinggemma2_sv_chunk_30s_walkthrough_demo::${HASH}_seg_0`;

/** A single-profile video search's final state as the AG-UI route snapshots
 * it: ``SearchOutput`` with each Vespa hit reshaped by
 * ``_format_public_result`` (``documentid``, ``start_time`` and ``end_time``
 * lifted out of the metadata). */
const STATE = {
  agent: 'search_agent',
  tenant_id: 'acme:walkthrough_demo',
  result: {
    query: 'people shoveling',
    enhanced_query: null,
    modality: 'video',
    search_mode: 'single_profile',
    profile: 'video_embeddinggemma2_sv_chunk_30s',
    profiles: null,
    rrf_k: null,
    degraded_profiles: [],
    degraded_query_rewrite: null,
    results: [
      {
        id: `${HASH}_seg_0`,
        document_id: DOCUMENT_ID,
        score: 14.826,
        metadata: {
          video_id: HASH,
          video_title: 'shoveling_snow.mp4',
          segment_id: 0,
          segment_description: 'A person in a red coat shovels snow off a driveway.',
          audio_transcript: '',
          source_id: HASH,
        },
        temporal_info: { start_time: 0.0, end_time: 1.0 },
      },
    ],
    total_results: 1,
    rlm_synthesis: null,
    rlm_telemetry: null,
    span_id: '00000000000000ab',
  },
};

let root: Root | undefined;
let host: HTMLElement | undefined;

afterEach(() => {
  act(() => root?.unmount());
  host?.remove();
  root = undefined;
  host = undefined;
});

function renderCard(): HTMLLIElement {
  (globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;
  host = document.createElement('div');
  document.body.append(host);
  root = createRoot(host);
  act(() => root!.render(<ResultPanel state={STATE} tenant="acme:walkthrough_demo" />));
  const cards = host.querySelectorAll<HTMLLIElement>('li.result-card');
  expect(cards).toHaveLength(1);
  return cards[0];
}

/** The card's rows as rendered, each row's own parts separated by `` | ``. */
function visibleRows(card: HTMLElement): string[] {
  return Array.from(card.children).map((row) =>
    Array.from(row.childNodes)
      .map((part) => part.textContent)
      .join(' | '),
  );
}

describe('a video search result card', () => {
  it('reads as filename, score, time range and modality, then the description, with the ids behind a toggle', () => {
    expect(visibleRows(renderCard())).toEqual([
      'shoveling_snow.mp4 | 14.826',
      '0:00–0:01 · video',
      'A person in a red coat shovels snow off a driveway.',
      'Ids',
      'Highly Relevant | Somewhat Relevant | Not Relevant',
    ]);
  });

  it('keeps the segment, video and document ids one click away', () => {
    const card = renderCard();
    const ids = card.querySelector<HTMLElement>('.result-ids')!;
    const toggle = ids.querySelector('button')!;
    expect([toggle.textContent, toggle.getAttribute('aria-expanded')]).toEqual(['Ids', 'false']);
    expect(ids.querySelectorAll('dl')).toHaveLength(0);
    act(() => toggle.click());
    expect(toggle.getAttribute('aria-expanded')).toBe('true');
    const list = ids.querySelector('dl')!;
    expect(list.getAttribute('aria-label')).toBe('Ids of shoveling_snow.mp4');
    expect(Array.from(list.querySelectorAll('dt, dd')).map((cell) => cell.textContent)).toEqual([
      'Segment',
      `${HASH}_seg_0`,
      'Video',
      HASH,
      'Document',
      DOCUMENT_ID,
    ]);
    expect(Array.from(card.querySelectorAll('[role="group"]')).map((group) => group.getAttribute('aria-label'))).toEqual([
      `Relevance of ${DOCUMENT_ID}`,
    ]);
    act(() => toggle.click());
    expect([toggle.getAttribute('aria-expanded'), ids.querySelectorAll('dl').length]).toEqual(['false', 0]);
  });
});

const VIDEO_HITS = [
  {
    id: '57985f49_seg_3',
    document_id: 'id:content:video_embeddinggemma2_sv_chunk_30s_acme_platform::57985f49_seg_3',
    score: 14.826,
    metadata: {
      video_id: '57985f49',
      video_title: 'cluster_networking_talk.mp4',
      segment_description: 'A speaker points at a diagram of pods joined by a virtual bridge.',
      audio_transcript: 'Every pod gets its own IP address.',
    },
    temporal_info: { start_time: 75.4, end_time: 81.0 },
  },
  {
    id: '2bcd2065_seg_0',
    document_id: 'id:content:video_embeddinggemma2_sv_chunk_30s_acme_platform::2bcd2065_seg_0',
    score: 10.388,
    metadata: {
      video_id: '2bcd2065',
      video_title: 'cni_plugins_demo.mp4',
      segment_description: 'A terminal lists the Calico pods in the kube-system namespace.',
    },
    temporal_info: { start_time: 0.0, end_time: 6.5 },
  },
];

const POD_NETWORKING =
  'Every pod gets its own IP address, and pods reach each other without NAT.\n\n---\n\n' +
  "The CNI plugin wires each pod's interface to the node bridge.";

const WIKI_PAGES = [
  {
    id: 'wiki_topic_acme_platform_pod_networking',
    document_id: 'id:content:wiki_pages_acme_platform::wiki_topic_acme_platform_pod_networking',
    score: 2.374,
    metadata: {
      doc_id: 'wiki_topic_acme_platform_pod_networking',
      tenant_id: 'acme:platform',
      page_type: 'topic',
      title: 'Pod networking',
      content: POD_NETWORKING,
      slug: 'pod-networking',
      query: 'how do pods talk to each other',
      agent_used: 'summarizer_agent',
      update_count: 3,
    },
  },
  {
    id: 'wiki_session_acme_platform_cni_choice',
    document_id: 'id:content:wiki_pages_acme_platform::wiki_session_acme_platform_cni_choice',
    score: 1.902,
    metadata: {
      doc_id: 'wiki_session_acme_platform_cni_choice',
      tenant_id: 'acme:platform',
      page_type: 'session',
      title: 'Session — which CNI plugin do we run',
      content: 'We run Calico rather than Flannel because it enforces network policies.',
      slug: 'which-cni-plugin-do-we-run',
      query: 'which CNI plugin do we run',
      agent_used: 'summarizer_agent',
      update_count: 1,
    },
  },
];

/** A gateway reply for a video search as the AG-UI route snapshots it: the
 * routed search's reply at the top level, again under ``downstream_result``,
 * and the tenant's wiki block, when given, under ``wiki``. */
function gatewayState(wiki?: unknown) {
  const downstream = {
    status: 'success',
    agent: 'search_agent',
    message: "Found 2 results for 'how do pods talk to each other'",
    results_count: 2,
    results: VIDEO_HITS,
    profile: 'video_embeddinggemma2_sv_chunk_30s',
    profiles: [],
    degraded_profiles: [],
    search_mode: 'single_profile',
    modality: 'video',
    span_id: '00000000000000ab',
  };
  return {
    agent: 'gateway_agent',
    tenant_id: 'acme:platform',
    result: {
      ...downstream,
      agent: 'gateway_agent',
      downstream_result: downstream,
      gateway: { complexity: 'simple', modality: 'video', generation_type: 'raw_results', routed_to: 'search_agent' },
      ...(wiki === undefined ? {} : { wiki }),
    },
  };
}

function renderPanel(state: unknown): HTMLElement {
  (globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;
  host = document.createElement('div');
  document.body.append(host);
  root = createRoot(host);
  act(() => root!.render(<ResultPanel state={state} tenant="acme:platform" />));
  return host.querySelector<HTMLElement>('aside.results')!;
}

const sectionsOf = (panel: HTMLElement) =>
  Array.from(panel.querySelectorAll(':scope > section')).map((section) => section.getAttribute('aria-label'));

const titlesOf = (section: Element) =>
  Array.from(section.querySelectorAll('.result-title')).map((title) => title.textContent);

const alertsOf = (panel: HTMLElement) => Array.from(panel.querySelectorAll('[role="alert"]')).map((p) => p.textContent);

describe('the wiki beside a search of another source', () => {
  it('lists the wiki pages in their own section below the search, as result cards', () => {
    const panel = renderPanel(
      gatewayState({ agent: 'wiki_search_agent', profile: 'wiki_semantic', results: WIKI_PAGES, results_count: 2 }),
    );
    expect(sectionsOf(panel)).toEqual(['Search by Gateway', 'From the wiki']);
    const [search, wiki] = Array.from(panel.querySelectorAll(':scope > section'));
    expect(titlesOf(search)).toEqual(['cluster_networking_talk.mp4', 'cni_plugins_demo.mp4']);
    expect(wiki.querySelector('h2')!.textContent).toBe('From the wiki');
    expect(titlesOf(wiki)).toEqual(['Pod networking', 'Session — which CNI plugin do we run']);
    expect(Array.from(wiki.querySelectorAll<HTMLElement>('li.result-card')).map(visibleRows)).toEqual([
      ['Pod networking | 2.374', POD_NETWORKING, 'Ids'],
      [
        'Session — which CNI plugin do we run | 1.902',
        'We run Calico rather than Flannel because it enforces network policies.',
        'Ids',
      ],
    ]);
    expect(alertsOf(panel)).toEqual([]);
  });

  it('names why the wiki search did not run, in one line', () => {
    const panel = renderPanel(gatewayState({ degraded: 'wiki search timed out after 4 s' }));
    expect(sectionsOf(panel)).toEqual(['Search by Gateway']);
    expect(alertsOf(panel)).toEqual(['From the wiki: unavailable (wiki search timed out after 4 s)']);
    expect(titlesOf(panel)).toEqual(['cluster_networking_talk.mp4', 'cni_plugins_demo.mp4']);
  });

  it("never shows another tenant's wiki pages, even with no search beside them", () => {
    const panel = renderPanel({
      agent: 'gateway_agent',
      tenant_id: 'acme:other',
      result: { message: 'Found 0 results', wiki: { results: WIKI_PAGES, results_count: 2 } },
    });
    expect(sectionsOf(panel)).toEqual([]);
    expect(titlesOf(panel)).toEqual([]);
    expect(alertsOf(panel)).toEqual([
      'These results belong to tenant acme:other, not acme:platform; they are not shown.',
    ]);
  });

  it.each([
    ['a reply without a wiki block', undefined],
    [
      'a wiki search that found no pages',
      { agent: 'wiki_search_agent', profile: 'wiki_semantic', results: [], results_count: 0 },
    ],
  ])('adds nothing for %s', (_, wiki) => {
    const panel = renderPanel(gatewayState(wiki));
    expect(sectionsOf(panel)).toEqual(['Search by Gateway']);
    expect(alertsOf(panel)).toEqual([]);
    expect(titlesOf(panel)).toEqual(['cluster_networking_talk.mp4', 'cni_plugins_demo.mp4']);
  });
});

const NOTES_QUERY = "what port does the web client's server listen on";
const NOTES_SPAN = '00000000000000c1';
const CODE_SPAN = '00000000000000c2';
const NOTE_HITS = [
  {
    document_id: 'acme_port_notes',
    document_url: '/acme_platform_notes/acme_port_notes.txt',
    title: 'Web Client Notes',
    page_number: null,
    page_count: 1,
    document_type: 'txt',
    content_preview: "Web Client Notes. The web client's server listens on port 8090 behind the ingress.",
    relevance_score: 1.0026,
    strategy_used: 'text',
    metadata: {},
  },
  {
    document_id: 'acme_heap_notes',
    document_url: '/acme_platform_notes/acme_heap_notes.txt',
    title: 'Vespa Sizing Notes',
    page_number: null,
    page_count: 1,
    document_type: 'txt',
    content_preview: 'Vespa Sizing Notes. The Vespa config server is given a two gigabyte heap.',
    relevance_score: 0.9007,
    strategy_used: 'text',
    metadata: {},
  },
];
const CODE_DOCUMENT_ID = 'id:content:code_lateon_mv_acme_platform::code_a1_web_server_serve_web_client_1_w0000';
const CODE_HIT = {
  id: 'code_a1_web_server_serve_web_client_1_w0000',
  document_id: CODE_DOCUMENT_ID,
  score: 8.715,
  metadata: {
    chunk_name: 'serve_web_client',
    code_id: 'web_server_serve_web_client_1',
    file_path: '/repo/web_server.py',
    source_id: 'web_server_serve_web_client_1',
    source_title: 'serve_web_client',
  },
};
const AUDIO_LATE = 'audio search timed out after 4 s';
const CODE_FAILED = "code search failed: EncoderUnavailableError: Query encoder for profile 'code_lateon_mv' is unavailable";

/** A gateway reply for a notes search of a tenant that also serves code, as
 * the AG-UI route snapshots it: the notes reply under ``downstream_result``,
 * the code reply under ``searched_with``, and the two lists merged rank by rank
 * with each hit tagged by its source and its search's span. With
 * ``codeDegraded`` the code search did not run and the hits are the notes'
 * alone. */
function notesAndCodeState({ codeDegraded, codeSpan = CODE_SPAN }: { codeDegraded?: string; codeSpan?: string | null } = {}) {
  const notes = {
    status: 'success',
    agent: 'document_agent',
    message: `Found 2 documents for '${NOTES_QUERY}'`,
    results_count: 2,
    results: NOTE_HITS,
    span_id: NOTES_SPAN,
  };
  const gateway = { complexity: 'simple', modality: 'document', generation_type: 'raw_results', routed_to: 'document_agent' };
  if (codeDegraded !== undefined)
    return {
      agent: 'gateway_agent',
      tenant_id: 'acme:platform',
      result: {
        ...notes,
        agent: 'gateway_agent',
        downstream_result: notes,
        gateway,
        searched_with: [{ source: 'code', degraded: codeDegraded }],
      },
    };
  const code = {
    status: 'success',
    agent: 'code_search_agent',
    message: `Found 1 results for '${NOTES_QUERY}'`,
    results_count: 1,
    results: [CODE_HIT],
    profile: 'code_lateon_mv',
    modality: 'code',
    span_id: codeSpan,
  };
  const [port, heap] = NOTE_HITS;
  return {
    agent: 'gateway_agent',
    tenant_id: 'acme:platform',
    result: {
      ...notes,
      agent: 'gateway_agent',
      message: `Found 3 results for '${NOTES_QUERY}'`,
      results_count: 3,
      results: [
        { ...port, source: 'document', span_id: NOTES_SPAN },
        { ...CODE_HIT, source: 'code', span_id: codeSpan },
        { ...heap, source: 'document', span_id: NOTES_SPAN },
      ],
      downstream_result: notes,
      gateway,
      searched_with: [{ source: 'code', ...code }],
    },
  };
}

const RELEVANCE_BUTTONS = 'Highly Relevant | Somewhat Relevant | Not Relevant';

describe('notes and code merged into one list', () => {
  afterEach(() => vi.unstubAllGlobals());

  it('names each card by the source it came from, in merged order', () => {
    const panel = renderPanel(notesAndCodeState());
    expect(sectionsOf(panel)).toEqual(['Search by Gateway']);
    expect(Array.from(panel.querySelectorAll<HTMLElement>('li.result-card')).map(visibleRows)).toEqual([
      [
        'Web Client Notes | 1.003',
        'document',
        "Web Client Notes. The web client's server listens on port 8090 behind the ingress.",
        'Ids',
        RELEVANCE_BUTTONS,
      ],
      ['code_a1_web_server_serve_web_client_1_w0000 | 8.715', 'code', 'Ids', RELEVANCE_BUTTONS],
      [
        'Vespa Sizing Notes | 0.901',
        'document',
        'Vespa Sizing Notes. The Vespa config server is given a two gigabyte heap.',
        'Ids',
        RELEVANCE_BUTTONS,
      ],
    ]);
    expect(alertsOf(panel)).toEqual([]);
  });

  it.each([
    [0, NOTES_SPAN, 'acme_port_notes'],
    [1, CODE_SPAN, CODE_DOCUMENT_ID],
  ])('rates card %i against the span of the search that returned it', async (index, span, resultId) => {
    const fetchFn = vi.fn(
      async () => new Response(JSON.stringify({ relevance: 'Highly Relevant', score: 1.0 }), { status: 200 }),
    );
    vi.stubGlobal('fetch', fetchFn);
    const panel = renderPanel(notesAndCodeState());
    const card = panel.querySelectorAll<HTMLElement>('li.result-card')[index];
    await act(async () => card.querySelector<HTMLButtonElement>('[role="group"] button')!.click());

    expect(fetchFn.mock.calls.length).toBe(1);
    const [url, init] = fetchFn.mock.calls[0] as unknown as [string, RequestInit];
    expect([url, init.method, JSON.parse(init.body as string)]).toEqual([
      '/ui-api/runtime/ag-ui/results/relevance',
      'POST',
      { span_id: span, result_id: resultId, relevance: 'Highly Relevant' },
    ]);
  });

  it('offers no rating for a hit whose search recorded no span', () => {
    const panel = renderPanel(notesAndCodeState({ codeSpan: null }));
    expect(
      Array.from(panel.querySelectorAll('li.result-card')).map((card) => card.querySelectorAll('[role="group"]').length),
    ).toEqual([1, 0, 1]);
  });

  it('names why the code search did not run, under the notes', () => {
    const panel = renderPanel(notesAndCodeState({ codeDegraded: CODE_FAILED }));
    expect(sectionsOf(panel)).toEqual(['Search by Gateway']);
    expect(titlesOf(panel)).toEqual(['Web Client Notes', 'Vespa Sizing Notes']);
    expect(alertsOf(panel)).toEqual([`Partial results: ${CODE_FAILED}.`]);
  });

  it('names every search beside the routed one that did not run', () => {
    const state = notesAndCodeState({ codeDegraded: CODE_FAILED });
    const result = state.result as { searched_with: unknown[] };
    result.searched_with.push({ source: 'audio', degraded: AUDIO_LATE });
    expect(alertsOf(renderPanel(state))).toEqual([`Partial results: ${CODE_FAILED}; ${AUDIO_LATE}.`]);
  });
});
