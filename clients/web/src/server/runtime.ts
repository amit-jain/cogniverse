import { HttpAgent } from '@ag-ui/client';
import type { ServerConfig } from './config.js';
import { TENANT_HEADER, tenantFetch, type TenantKeys } from './tenants.js';

export class RuntimeUnavailableError extends Error {}

/** Names of the agents the Cogniverse runtime serves, in registry order. */
export async function listAgents(
  config: ServerConfig,
  fetchFn: typeof fetch = fetch,
): Promise<string[]> {
  let response: Response;
  try {
    response = await fetchFn(`${config.runtimeUrl}/agents/`, {
      signal: AbortSignal.timeout(10000),
    });
  } catch (error) {
    throw new RuntimeUnavailableError(
      `The Cogniverse runtime at ${config.runtimeUrl} did not answer (${
        error instanceof Error ? error.name : 'unknown error'
      }).`,
    );
  }
  if (!response.ok)
    throw new RuntimeUnavailableError(
      `The Cogniverse runtime answered the agent list with HTTP ${response.status}.`,
    );
  const body = (await response.json()) as { agents?: unknown };
  if (
    !Array.isArray(body.agents) ||
    !body.agents.every((name) => typeof name === 'string')
  )
    throw new RuntimeUnavailableError(
      'The Cogniverse runtime answered the agent list without an agents array.',
    );
  return body.agents;
}

/** One AG-UI agent per Cogniverse agent, each running on the runtime's
 * /ag-ui surface with ``tenant``'s harness key. */
export function cogniverseAgents(
  config: ServerConfig,
  names: string[],
  keys: TenantKeys,
  tenant: string | undefined,
  fetchFn: typeof fetch = fetch,
): Record<string, HttpAgent> {
  return Object.fromEntries(
    names.map((name) => [
      name,
      new HttpAgent({
        agentId: name,
        url: `${config.runtimeUrl}/ag-ui/${encodeURIComponent(name)}`,
        headers: tenant ? { [TENANT_HEADER]: tenant } : {},
        fetch: runStreamFetch(tenantFetch(keys, tenant, fetchFn)),
      }),
    ]),
  );
}

/** The code of the ``RUN_ERROR`` a run's stream ends with when the runtime's stream fails. */
export const STREAM_ENDED_CODE = 'runtime_stream_ended';

const FRAME_END = [0x0a, 0x0a];

function frameEnd(bytes: Uint8Array): number {
  for (let i = bytes.length - 2; i >= 0; i--)
    if (bytes[i] === FRAME_END[0] && bytes[i + 1] === FRAME_END[1]) return i + 2;
  return 0;
}

function concat(a: Uint8Array, b: Uint8Array): Uint8Array {
  const joined = new Uint8Array(a.length + b.length);
  joined.set(a);
  joined.set(b, a.length);
  return joined;
}

/** Why a runtime stream failed: undici's cause (``Body Timeout Error``,
 * ``other side closed``) behind its generic ``terminated``. */
function streamFailure(error: unknown): string {
  const cause = (error as { cause?: unknown } | null)?.cause;
  if (cause instanceof Error) return cause.message;
  return error instanceof Error ? error.message : String(error);
}

/**
 * ``body`` as whole SSE frames that end in a ``RUN_ERROR`` frame naming the
 * failure when the runtime's stream fails mid-run (a reset connection, a body
 * timeout), so the stream itself never errors. ``@ag-ui/client`` cancels the
 * reader of an errored stream when it tears down and rethrows the rejection
 * from a detached promise, which ends the process. An abort of the run's own
 * ``signal`` still errors the stream, which the client reports as the run's
 * abort. A frame cut short by the failure is dropped.
 */
export function untilRunError(body: ReadableStream<Uint8Array>, signal?: AbortSignal | null): ReadableStream<Uint8Array> {
  const reader = body.getReader();
  let tail = new Uint8Array(0);
  return new ReadableStream<Uint8Array>({
    // Reads until it has a whole frame to hand on: a pull that enqueues
    // nothing is not called again.
    async pull(controller) {
      for (;;) {
        let chunk;
        try {
          chunk = await reader.read();
        } catch (error) {
          if (signal?.aborted) {
            controller.error(error);
            return;
          }
          const event = {
            type: 'RUN_ERROR',
            message: `The Cogniverse runtime stream ended before the run finished (${streamFailure(error)}).`,
            code: STREAM_ENDED_CODE,
          };
          controller.enqueue(new TextEncoder().encode(`data: ${JSON.stringify(event)}\n\n`));
          controller.close();
          return;
        }
        if (chunk.done) {
          if (tail.length) controller.enqueue(tail);
          controller.close();
          return;
        }
        const bytes = concat(tail, chunk.value);
        const end = frameEnd(bytes);
        tail = bytes.slice(end);
        if (end) {
          controller.enqueue(bytes.slice(0, end));
          return;
        }
      }
    },
    // The consumer is done with the run; a stream that already failed has
    // nothing left to report.
    cancel: (reason) => reader.cancel(reason).catch(() => undefined),
  });
}

type RunFetch = (url: string, init?: RequestInit) => Promise<Response>;

/** ``fetchFn`` with each run's event stream read through ``untilRunError``. */
export function runStreamFetch(fetchFn: RunFetch): RunFetch {
  return async (url, init) => {
    const response = await fetchFn(url, init);
    if (!response.ok || !response.body) return response;
    return new Response(untilRunError(response.body, init?.signal), {
      status: response.status,
      statusText: response.statusText,
      headers: response.headers,
    });
  };
}

export interface AgentStatus {
  name: string;
  status: 'online' | 'offline';
  /** The registry's last health check of the agent, when it answered. */
  health?: string;
  message?: string;
}

export interface AgentsStatus {
  runtime: string;
  reason?: string;
  agents: AgentStatus[];
}

const STATUS_TIMEOUT_MS = 10_000;

/**
 * Whether the runtime and each of ``names`` can serve: the runtime's
 * ``/health`` answers, and ``/agents/{name}`` finds the agent registered.
 * An agent is online only while the runtime reports itself healthy or
 * degraded.
 */
export async function agentsStatus(
  config: ServerConfig,
  names: string[],
  fetchFn: typeof fetch = fetch,
): Promise<AgentsStatus> {
  let health: Response;
  try {
    health = await fetchFn(`${config.runtimeUrl}/health`, { signal: AbortSignal.timeout(STATUS_TIMEOUT_MS) });
  } catch (error) {
    throw new RuntimeUnavailableError(
      `The Cogniverse runtime at ${config.runtimeUrl} did not answer (${
        error instanceof Error ? error.name : 'unknown error'
      }).`,
    );
  }
  const body = (await health.json().catch(() => null)) as { status?: unknown; reason?: unknown } | null;
  const runtime = typeof body?.status === 'string' ? body.status : `HTTP ${health.status}`;
  const serving = health.ok && (runtime === 'healthy' || runtime === 'degraded');
  const reason = typeof body?.reason === 'string' ? body.reason : undefined;
  const agents = await Promise.all(
    names.map(async (name): Promise<AgentStatus> => {
      if (!serving) return { name, status: 'offline', message: `The runtime is ${runtime}${reason ? `: ${reason}` : ''}.` };
      let response: Response;
      try {
        response = await fetchFn(`${config.runtimeUrl}/agents/${encodeURIComponent(name)}`, {
          signal: AbortSignal.timeout(STATUS_TIMEOUT_MS),
        });
      } catch {
        return { name, status: 'offline', message: 'The agent did not answer.' };
      }
      if (response.status === 404) return { name, status: 'offline', message: 'Not registered.' };
      if (!response.ok) return { name, status: 'offline', message: `HTTP ${response.status}.` };
      const agent = (await response.json().catch(() => null)) as { health_status?: unknown } | null;
      return typeof agent?.health_status === 'string'
        ? { name, status: 'online', health: agent.health_status }
        : { name, status: 'online' };
    }),
  );
  return reason ? { runtime, reason, agents } : { runtime, agents };
}
