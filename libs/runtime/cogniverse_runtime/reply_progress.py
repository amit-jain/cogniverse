"""What a gateway request shows of its reply while the reply is being made.

A search that is followed by more work (a plan, a written answer) shows its
hits as soon as it has them, an answer its sentences one by one, a report its
summary and then its findings and recommendations one by one, and a coding step
its program line by line. Each is a
``partial`` progress event (``cogniverse_core.agents.base``) whose ``phase``
is one of the constants below. The reply the request ends on carries all of
it, so a caller that reads only that one misses nothing.
"""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Mapping, Optional, get_args

from cogniverse_core.agents.base import emit_progress_event, progress_collected

# The hits a round found: ``{round, replaces, reply}``. ``reply`` is the reply
# so far. ``replaces`` names the round whose hits and answer these replace;
# None for the first round.
RESULTS_PHASE = "results"
# One more sentence of the round's answer: ``{round, index, sentence,
# sources}``, with the cited hits as the reply's ``written.sources`` has them.
ANSWER_SENTENCE_PHASE = "answer_sentence"
# One more part of the report written from the round's hits: ``{round, index,
# part: {kind, text}}``, ``kind`` one of ``summary``, ``finding`` and
# ``recommendation``.
REPORT_PART_PHASE = "report_part"
# One more step of the program a coding step writes beside the rounds:
# ``{attempt, state, index, lines, reason}``. ``writing`` adds ``lines`` after
# the attempt's first ``index`` lines, ``running`` is the whole program not yet
# run or checked, ``passed`` and ``failed`` are how that ended, and
# ``withdrawn`` takes it back for ``reason``. An attempt replaces the one
# before it; no round does.
PROGRAM_PHASE = "program"
# Another round of searches is being planned: ``{round, missing}``. Nothing is
# replaced until that round's hits.
SEARCHING_AGAIN_PHASE = "searching_again"
# The round's answer or report does not stand: ``{round, reason, restores}``.
# ``restores`` names the earlier round whose hits and answer stand again; None
# when the round's own hits stand, without an answer.
ANSWER_WITHDRAWN_PHASE = "answer_withdrawn"

# Deep synthesis is reading the hits: a status beside the reply, no part of it.
DEEP_SYNTHESIS_PHASE = "deep_synthesis"

REPLY_PHASES = (
    RESULTS_PHASE,
    ANSWER_SENTENCE_PHASE,
    REPORT_PART_PHASE,
    PROGRAM_PHASE,
    SEARCHING_AGAIN_PHASE,
    ANSWER_WITHDRAWN_PHASE,
)

# Whether a gateway request gets a written answer: ``auto`` as the router
# decides, ``always`` for every search, ``never`` for none.
ANSWER_CONTEXT_KEY = "answer"
AnswerSetting = Literal["auto", "always", "never"]


def answer_setting(context: Mapping[str, Any]) -> AnswerSetting:
    """The request's ``answer`` setting; ``auto`` when it names none.

    Raises:
        ValueError: ``context["answer"]`` is none of the settings.
    """
    setting = context.get(ANSWER_CONTEXT_KEY, "auto")
    if setting not in get_args(AnswerSetting):
        raise ValueError(
            f"context['{ANSWER_CONTEXT_KEY}'] must be one of "
            f"{', '.join(get_args(AnswerSetting))}, got {setting!r}"
        )
    return setting


class ShownProgram:
    """The program one coding step has shown the request's caller."""

    _MESSAGES = {
        "writing": "Writing the program",
        "running": "Running and checking the program",
        "passed": "The program ran and passed its check",
        "failed": "The program did not pass its check",
    }

    def __init__(self) -> None:
        self._attempt: Optional[int] = None
        self._ended = False

    def step(self, step: Mapping[str, Any]) -> None:
        """Show one ``ProgramStep``; nothing once the coding step has ended."""
        if self._ended:
            return
        withdrawn = step["state"] == "withdrawn"
        self._attempt = None if withdrawn else step["attempt"]
        emit_progress_event(
            PROGRAM_PHASE,
            f"Program withdrawn: {step['reason']}"
            if withdrawn
            else self._MESSAGES[step["state"]],
            dict(step),
        )

    def end(self, withdrawn: Optional[str] = None) -> None:
        """The coding step ended: what it shows stays until the reply, or is
        taken back for the reason ``withdrawn``."""
        if withdrawn is not None and self._attempt is not None:
            self.step(
                {
                    "attempt": self._attempt,
                    "state": "withdrawn",
                    "index": 0,
                    "lines": [],
                    "reason": withdrawn,
                }
            )
        self._ended = True


class ReplyProgress:
    """The rounds one gateway request has shown its caller.

    ``held`` shows nothing: the tenant's output rails check the finished
    reply, so no part of it may leave before that.
    """

    def __init__(self, held: bool) -> None:
        self.shown = progress_collected() and not held
        self._round = 0
        self._parts = 0
        self._reporting = False

    def results(self, reply: Dict[str, Any]) -> None:
        """Show ``reply``, whose hits open a round and replace the earlier
        round's hits and answer. The routed search's own reply inside it
        repeats its hits and is left out."""
        if not self.shown:
            return
        earlier = self._round or None
        self._round += 1
        self._parts = 0
        self._reporting = False
        emit_progress_event(
            RESULTS_PHASE,
            reply["message"],
            {
                "round": self._round,
                "replaces": earlier,
                "reply": {
                    key: value
                    for key, value in reply.items()
                    if key != "downstream_result"
                },
            },
        )

    def sentence(self, sentence: Dict[str, Any], sources: List[Dict[str, Any]]) -> None:
        """Show the next sentence of the round's answer."""
        emit_progress_event(
            ANSWER_SENTENCE_PHASE,
            sentence["text"],
            {
                "round": self._round,
                "index": self._parts,
                "sentence": sentence,
                "sources": sources,
            },
        )
        self._parts += 1

    def report_part(self, part: Dict[str, str]) -> None:
        """Show the next part of the report written from the round's hits."""
        emit_progress_event(
            REPORT_PART_PHASE,
            part["text"],
            {"round": self._round, "index": self._parts, "part": part},
        )
        self._parts += 1
        self._reporting = True

    def program(self) -> Optional[ShownProgram]:
        """What a coding step shows its program on; None when nothing is
        shown."""
        return ShownProgram() if self.shown else None

    def searching_again(self, missing: str) -> None:
        if self.shown:
            emit_progress_event(
                SEARCHING_AGAIN_PHASE,
                f"Searching again for: {missing}",
                {"round": self._round + 1, "missing": missing},
            )

    def synthesizing(self) -> None:
        emit_progress_event(DEEP_SYNTHESIS_PHASE, "Running deep synthesis")

    def answered(self, written: Dict[str, Any]) -> None:
        """Withdraw what the round showed of its answer or report when
        ``written``, how that ended, is ``unavailable``."""
        if self._parts and written["status"] == "unavailable":
            self._withdraw(written["reason"], None)

    def restore_earlier(self, reason: str) -> None:
        """Take the round back: the earlier one's hits and answer stand."""
        if self.shown:
            self._withdraw(reason, self._round - 1)

    def _withdraw(self, reason: str, restores: Optional[int]) -> None:
        emit_progress_event(
            ANSWER_WITHDRAWN_PHASE,
            f"{'Report' if self._reporting else 'Answer'} withdrawn: {reason}",
            {"round": self._round, "reason": reason, "restores": restores},
        )


# The progress of a request nothing is shown of.
NOTHING_SHOWN = ReplyProgress(held=True)
