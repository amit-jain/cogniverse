import { describe, expect, it } from 'vitest';
import {
  goldenSetPath,
  goldenSetRows,
  goldenSetSaved,
  markRetrieved,
  pairName,
  successMatrix,
  type QueryScores,
  type StrategyScores,
} from '../src/client/ops/evaluation';

function scores(profile: string, strategy: string, success_rate: number): StrategyScores {
  return { profile, strategy, queries: 1, mrr: 0, ndcg: 0, recall_at_1: 0, recall_at_5: 0, precision_at_5: 0, success_rate };
}

describe('successMatrix', () => {
  it('places each success rate by profile and strategy, both sorted', () => {
    expect(
      successMatrix([scores('video', 'hybrid', 0.5), scores('audio', 'bm25', 1), scores('video', 'bm25', 0)]),
    ).toEqual({
      profiles: ['audio', 'video'],
      strategies: ['bm25', 'hybrid'],
      cells: [
        [1, null],
        [0, 0.5],
      ],
    });
  });

  it('is empty without scores', () => {
    expect(successMatrix([])).toEqual({ profiles: [], strategies: [], cells: [] });
  });
});

describe('markRetrieved', () => {
  const query: QueryScores = {
    profile: 'video',
    strategy: 'hybrid',
    query: 'a red car',
    expected: ['red_car', 'garage'],
    retrieved: ['beach', 'red_car', 'x', 'y', 'garage', 'z'],
    searched_at: '2026-10-05T10:00:00+00:00',
    trace_id: null,
    mrr: 0.5,
    ndcg: 0,
    recall_at_1: 0,
    recall_at_5: 1,
    precision_at_5: 0.4,
  };

  it('marks the first five sources expected or not', () => {
    expect(markRetrieved(query)).toEqual([
      { source: 'beach', expected: false },
      { source: 'red_car', expected: true },
      { source: 'x', expected: false },
      { source: 'y', expected: false },
      { source: 'garage', expected: true },
    ]);
    expect(markRetrieved(query, 2).map((item) => item.source)).toEqual(['beach', 'red_car']);
  });

  it('names a profile and strategy pair', () => {
    expect(pairName(query)).toBe('video / hybrid');
  });
});

describe('golden set uploads', () => {
  it('reads the rows of a JSON array file as they are', () => {
    const rows = [
      { query: ' sunset over the sea ', expected_videos: 'sunset, beach', source: 'qa.json' },
      { query: 'a red car', expected_videos: ['red_car'] },
    ];
    expect(goldenSetRows('golden.json', JSON.stringify(rows))).toEqual(rows);
  });

  it('names the file that is not JSON or not an array of rows', () => {
    expect(() => goldenSetRows('golden.json', '{"query": ')).toThrow(new Error('golden.json is not valid JSON.'));
    expect(() => goldenSetRows('golden.json', '{"query": "a red car"}')).toThrow(
      new Error('golden.json is not a golden set: it holds no JSON array of rows.'),
    );
  });

  it("saves to the tenant's golden set route and says what was stored", () => {
    expect(goldenSetPath('acme:prod')).toBe('/admin/tenants/acme%3Aprod/golden_set_ground_truth');
    expect(goldenSetSaved({ tenant_id: 'acme:prod', row_count: 3, version: 2, active: {} })).toBe(
      'Saved 3 rows as version 2 of the golden set of acme:prod.',
    );
    expect(goldenSetSaved({ tenant_id: 'acme:prod', row_count: 1, version: 1, active: {} })).toBe(
      'Saved 1 row as version 1 of the golden set of acme:prod.',
    );
  });
});
