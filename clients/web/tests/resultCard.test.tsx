// @vitest-environment jsdom
import { act } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { afterEach, describe, expect, it } from 'vitest';
import { ResultPanel } from '../src/client/ResultCards';

const HASH = '7a3f548576b6e9070d4604e883c6a98c78e22c2862a21af70d57e887457f047d';
const DOCUMENT_ID = `id:content:video_colpali_smol500_mv_frame_walkthrough_demo::${HASH}_seg_0`;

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
    profile: 'video_colpali_smol500_mv_frame',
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
