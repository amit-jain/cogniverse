import type { AbstractAgent, ActivityMessage } from '@ag-ui/client';
import { CopilotChat, useAgent, useCopilotKit } from '@copilotkit/react-core/v2';
import { useEffect, useRef, useState } from 'react';
import { agentLabel } from './api';
import { newId } from './ids';
import { NOTICE_ACTIVITY, type Notice } from './Notice';
import { ResultPanel, resultGroupsOf, routedSourceOf, type Rating } from './ResultCards';
import { Annotations, History, SessionBar, SessionEvaluation, SummarizeResults } from './SearchSession';
import {
  DEFAULT_SETTINGS,
  loadAnnotations,
  loadTurns,
  messageText,
  saveAnnotations,
  saveTurns,
  spanIdsOf,
  withAnnotation,
  type AnnotationRecord,
  type SearchSettings,
  type TurnRecord,
} from './session';

/** The CUSTOM event the runtime emits for each agent progress update. */
export const STATUS_EVENT = 'cogniverse.status';
/** The CUSTOM event for each step of a gateway reply being made. */
export const REPLY_EVENT = 'cogniverse.reply';

/** The codes a run reports when it was aborted rather than failed. */
const ABORT_CODES = new Set(['abort', 'STOPPED']);

/** What the conversation says about a run that did not finish: why it
 * failed, or that it was cancelled. */
export function runNotice(failure: { message?: string; code?: string } | undefined, stopped: boolean): Notice | undefined {
  if (stopped) return { tone: 'cancelled', text: 'You cancelled this run.' };
  if (!failure) return undefined;
  if (failure.code && ABORT_CODES.has(failure.code)) return { tone: 'cancelled', text: 'The run was cancelled.' };
  return { tone: 'error', text: `The run failed: ${failure.message || 'no reason given'}` };
}

/** A notice as a message of the conversation; activity messages are never
 * sent to an agent. */
export function noticeMessage(id: string, notice: Notice): ActivityMessage {
  return { id, role: 'activity', activityType: NOTICE_ACTIVITY, content: { ...notice } };
}

/** "1 message", "3 messages": the user and assistant turns of a conversation. */
export function messageCount(messages: { role: string }[]): string {
  const count = messages.filter((message) => message.role === 'user' || message.role === 'assistant').length;
  return `${count} ${count === 1 ? 'message' : 'messages'}`;
}

/** The question of the conversation's latest user message. */
function lastQuery(messages: readonly { role: string; content?: unknown }[]): string {
  for (let index = messages.length - 1; index >= 0; index--)
    if (messages[index].role === 'user') return messageText(messages[index].content);
  return '';
}

/** The record of a finished run: its question and what its searches found. */
export function turnRecord(query: string, snapshot: unknown, at: string): TurnRecord {
  const groups = snapshot === undefined ? [] : resultGroupsOf(snapshot);
  const searched = groups.length > 0;
  const first = groups[0]?.facts;
  return {
    query,
    at,
    results: searched ? groups.reduce((total, group) => total + group.items.length, 0) : undefined,
    spanIds: groups.flatMap((group) => (group.spanId ? [group.spanId] : [])),
    profile: first?.profile ?? (first?.profiles.length ? first.profiles.join(', ') : undefined),
  };
}

/** What a run shows before its reply. */
interface Progress {
  message: string;
  themes: string[];
  draft: string;
  /** The sentences of the answer being written. */
  answer: string[];
  /** The parts of the report being written. */
  report: ReportPart[];
  /** The program a coding step is writing. */
  program?: Program;
}

/** One part of a report: its summary, or one of its findings or
 * recommendations. */
export interface ReportPart {
  kind: 'summary' | 'finding' | 'recommendation';
  text: string;
}

/** One attempt's program as far as it is written, and what became of it. */
export interface Program {
  attempt: number;
  state: 'writing' | 'running' | 'passed' | 'failed';
  lines: string[];
}

const PROGRAM_LABELS: Record<Program['state'], string> = {
  writing: 'Program being written, not run or checked yet',
  running: 'Program being run, not checked yet',
  passed: 'Program, run and checked',
  failed: 'Program that did not pass its check',
};

const NO_PROGRESS: Progress = { message: '', themes: [], draft: '', answer: [], report: [] };

/** Whether a step of the reply takes what was written of it off the screen: a
 * round's hits or a withdrawal. */
function clears(phase: unknown): boolean {
  return phase === 'results' || phase === 'answer_withdrawn';
}

/** The sentences on screen after one step of the reply: a sentence is added,
 * a round's hits or a withdrawal clear them, and a further search leaves
 * them until its hits are there. */
export function answerAfter(answer: string[], step: unknown): string[] {
  const { phase, sentence } = step as { phase?: unknown; sentence?: { text: string; cites: number[] } };
  if (phase === 'answer_sentence' && sentence)
    return [...answer, `${sentence.text} ${sentence.cites.map((cite) => `[${cite}]`).join('')}`];
  return clears(phase) ? [] : answer;
}

/** The parts of a report on screen after one step of the reply. */
export function reportAfter(report: ReportPart[], step: unknown): ReportPart[] {
  const { phase, part } = step as { phase?: unknown; part?: ReportPart };
  if (phase === 'report_part' && part) return [...report, part];
  return clears(phase) ? [] : report;
}

/** The program on screen after one step of the reply: an attempt replaces the
 * one before it, and only its own withdrawal takes it off. */
export function programAfter(program: Program | undefined, step: unknown): Program | undefined {
  const { phase, attempt, state, index, lines } = step as {
    phase?: unknown;
    attempt: number;
    state: Program['state'] | 'withdrawn';
    index: number;
    lines: string[];
  };
  if (phase !== 'program') return program;
  if (state === 'withdrawn') return undefined;
  const written = program?.attempt === attempt ? program.lines : [];
  return { attempt, state, lines: state === 'writing' ? [...written.slice(0, index), ...lines] : written };
}

/** What the status line says at one step of the reply. */
function stepMessage(step: { phase: string; message: string }): string {
  if (step.phase === 'answer_sentence') return 'Writing the answer';
  if (step.phase === 'report_part') return 'Writing the report';
  return step.message;
}

function ReportBeingWritten({ parts }: { parts: ReportPart[] }) {
  const texts = (kind: ReportPart['kind']) => parts.filter((part) => part.kind === kind).map((part) => part.text);
  const lists: [string, string[]][] = [
    ['Key findings', texts('finding')],
    ['Recommendations', texts('recommendation')],
  ];
  return (
    <div className="draft-summary" aria-label="Report being written">
      {texts('summary').map((text) => (
        <p key={text}>{text}</p>
      ))}
      {lists
        .filter(([, entries]) => entries.length > 0)
        .map(([heading, entries]) => (
          <section key={heading} aria-label={heading}>
            <h4>{heading}</h4>
            <ul>
              {entries.map((entry, index) => (
                <li key={index}>{entry}</li>
              ))}
            </ul>
          </section>
        ))}
    </div>
  );
}

/** The chat input while a conversation's history loads: it sends nothing,
 * since a message sent then is answered before the history lands. */
const LOADING_INPUT = { onSubmitMessage: undefined, textArea: { disabled: true } };

export function AgentWorkspace({
  tenant,
  agentName,
  threadId,
  onNewThread,
  settings = DEFAULT_SETTINGS,
  onSettings = () => undefined,
}: {
  tenant: string;
  agentName: string;
  threadId: string;
  onNewThread: () => void;
  settings?: SearchSettings;
  onSettings?: (settings: SearchSettings) => void;
}) {
  const { agent } = useAgent({ agentId: agentName });
  const { copilotkit } = useCopilotKit();
  const [progress, setProgress] = useState<Progress>(NO_PROGRESS);
  const [turns, setTurns] = useState<TurnRecord[]>(() => loadTurns(tenant, threadId));
  const [annotations, setAnnotations] = useState<AnnotationRecord[]>(() => loadAnnotations(tenant, threadId));
  const [latencyMs, setLatencyMs] = useState<number>();
  const failure = useRef<{ message?: string; code?: string }>(undefined);
  const stopped = useRef(false);
  const startedAt = useRef(0);
  const snapshot = useRef<unknown>(undefined);
  const restoring = useRef(false);
  /** The agent and thread whose history is loaded. */
  const [loaded, setLoaded] = useState<{ agent: AbstractAgent; threadId: string }>();
  const loading = loaded?.agent !== agent || loaded.threadId !== threadId;

  useEffect(() => {
    // A connect detached before its run ended finalizes too; only an ended
    // run has loaded the thread.
    let ended = false;
    const subscription = agent.subscribe({
      onRunStartedEvent: ({ event }) => {
        setProgress(NO_PROGRESS);
        restoring.current = event.runId.startsWith('restore-');
      },
      onRunInitialized: () => {
        ended = false;
        failure.current = undefined;
        stopped.current = false;
        snapshot.current = undefined;
        startedAt.current = performance.now();
      },
      onCustomEvent: ({ event }) => {
        if (event.name === REPLY_EVENT) {
          const step = event.value as { phase: string; message: string };
          setProgress((previous) => ({
            ...previous,
            message: stepMessage(step),
            answer: answerAfter(previous.answer, step),
            report: reportAfter(previous.report, step),
            program: programAfter(previous.program, step),
          }));
          return;
        }
        if (event.name !== STATUS_EVENT) return;
        const value = event.value as { message?: unknown; themes?: unknown; summary?: unknown };
        if (typeof value?.message !== 'string') return;
        const message = value.message;
        setProgress((previous) => ({
          ...previous,
          message,
          themes: Array.isArray(value.themes)
            ? value.themes.filter((theme): theme is string => typeof theme === 'string')
            : previous.themes,
          draft: typeof value.summary === 'string' ? value.summary : previous.draft,
        }));
      },
      onStateSnapshotEvent: ({ event }) => {
        snapshot.current = event.snapshot;
        // These hits are this run's, whose time is not known before it ends.
        setLatencyMs(undefined);
      },
      onTextMessageStartEvent: () => {
        setProgress((previous) => ({ ...previous, answer: [], report: [], program: undefined }));
      },
      onRunFinishedEvent: () => {
        ended = true;
      },
      onRunErrorEvent: ({ event }) => {
        ended = true;
        failure.current = { message: event.message, code: event.code };
      },
      onRunFailed: ({ error }) => {
        ended = true;
        failure.current ??= { message: error.message };
      },
      onRunFinalized: ({ messages }) => {
        setProgress(NO_PROGRESS);
        if (ended) setLoaded({ agent, threadId });
        // A restored conversation is not a run of this page.
        if (!restoring.current) {
          setLatencyMs(performance.now() - startedAt.current);
          const record = turnRecord(lastQuery(messages), snapshot.current, new Date().toISOString());
          setTurns((previous) => {
            const next = [...previous, record];
            saveTurns(tenant, threadId, next);
            return next;
          });
        }
        restoring.current = false;
        const notice = runNotice(failure.current, stopped.current);
        failure.current = undefined;
        stopped.current = false;
        if (!notice) return;
        return { messages: [...messages, noticeMessage(newId(), notice)] };
      },
    });
    return () => subscription.unsubscribe();
  }, [agent, tenant, threadId]);

  const stop = () => {
    stopped.current = true;
    copilotkit.stopAgent({ agent });
  };

  const rated = (rating: Rating) =>
    setAnnotations((previous) => {
      const next = withAnnotation(previous, {
        ...rating,
        query: lastQuery(agent.messages),
        at: new Date().toISOString(),
      });
      saveAnnotations(tenant, threadId, next);
      return next;
    });

  const query = lastQuery(agent.messages);
  const groups = resultGroupsOf(agent.state);
  const hits = groups.flatMap((group) => group.hits);
  const userTurns = agent.messages.filter((message) => message.role === 'user').length;

  return (
    <div className="workspace">
      <header className="workspace-header">
        <h1>{agentLabel(agentName)}</h1>
        <p className="workspace-facts" aria-label="Conversation">
          {tenant} · {loading ? 'loading conversation' : messageCount(agent.messages)}
        </p>
        {progress.message && (
          <p className="status" role="status">
            {progress.message}
          </p>
        )}
        <button className="new-thread" onClick={onNewThread}>
          New conversation
        </button>
      </header>
      <SessionBar threadId={threadId} turns={userTurns} settings={settings} onSettings={onSettings} />
      {(progress.themes.length > 0 ||
        progress.draft ||
        progress.answer.length > 0 ||
        progress.report.length > 0 ||
        progress.program) && (
        <div className="progress-detail" aria-label="Progress">
          {progress.themes.length > 0 && <p className="status">{`Themes: ${progress.themes.slice(0, 3).join(', ')}`}</p>}
          {progress.draft && <p className="draft-summary">{progress.draft}</p>}
          {progress.answer.length > 0 && (
            <p className="draft-summary" aria-label="Answer being written">
              {progress.answer.join(' ')}
            </p>
          )}
          {progress.report.length > 0 && <ReportBeingWritten parts={progress.report} />}
          {progress.program && (
            <figure className="code-file" aria-label="Program">
              <figcaption>{PROGRAM_LABELS[progress.program.state]}</figcaption>
              <pre>{progress.program.lines.join('\n')}</pre>
            </figure>
          )}
        </div>
      )}
      <div className="workspace-body">
        <section className="chat">
          <CopilotChat
            agentId={agentName}
            threadId={threadId}
            onStop={agent.isRunning ? stop : undefined}
            input={loading ? LOADING_INPUT : undefined}
            labels={{ chatInputPlaceholder: `Ask ${agentLabel(agentName)}…` }}
          />
        </section>
        <ResultPanel
          state={agent.state}
          tenant={tenant}
          run={{ query, latencyMs, minScore: settings.minScore }}
          onRated={rated}
        >
          {hits.length > 0 && (
            <SummarizeResults
              key={`${threadId}-${turns.length}`}
              tenant={tenant}
              query={query}
              hits={hits}
              source={routedSourceOf(agent.state)}
              ran={agentName}
            />
          )}
          <Annotations tenant={tenant} threadId={threadId} agent={agentName} turns={turns} annotations={annotations} />
          <SessionEvaluation tenant={tenant} threadId={threadId} spanIds={spanIdsOf(turns)} />
          <History turns={turns} />
        </ResultPanel>
      </div>
    </div>
  );
}
