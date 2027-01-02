"""
Coding Agent — iterative code generation with semantic code search and sandboxed execution.

Searches code semantically on the tenant's default code profile (tree-sitter AST
chunks), plans implementation via DSPy,
generates code, executes in an OpenShell sandbox, evaluates output, and iterates.
Advertised client tools select workspace turns that suspend for tool results.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import shlex
import shutil
import tempfile
import uuid
from typing import Annotated, Any, Callable, Dict, List, Literal, NamedTuple, Optional

import dspy
from pydantic import BaseModel, Field
from pydantic.json_schema import SkipJsonSchema

from cogniverse_agents.code_references import code_names
from cogniverse_agents.memory_aware_mixin import MemoryAwareMixin
from cogniverse_agents.mixins.rlm_aware_mixin import RLMAwareMixin
from cogniverse_core.agents.a2a_agent import A2AAgent, A2AAgentConfig
from cogniverse_core.agents.base import AgentDeps, AgentInput, AgentOutput
from cogniverse_core.agents.rlm_options import RLMOptions
from cogniverse_foundation.config.body_bounded_lm import BodyBoundedLM
from cogniverse_foundation.config.token_budget import (
    ContextWindowUnavailableError,
    TokenCountUnavailableError,
)
from cogniverse_foundation.dspy import (
    LMOutputIncomplete,
    LMReplyCutOff,
    TextFieldsAdapter,
)

logger = logging.getLogger(__name__)

WORKSPACE_MAX_ROUNDS = 8
WORKSPACE_ACTION_MAX_ATTEMPTS = 3
# The most one LM reply of a coding task may write: a program, or a file a
# workspace tool is given, is one reply. About 400 lines of Python.
CODING_MAX_OUTPUT_TOKENS = 4096
# What a plan can change: the one program of a sandbox run, or the files behind
# the client's tools.
SANDBOX_PROGRAM = (
    "one new file that runs alone in an empty sandbox; no existing file can be "
    "changed or imported"
)
CLIENT_WORKSPACE = (
    "the user's workspace, whose files the client's tools read and change"
)
# What the writer and the check read when no existing code was found.
NO_CODE_CONTEXT = "No existing code context available."
# Program replies that may come back cut or without a field before the task
# gives up.
MAX_INCOMPLETE_GENERATIONS = 2
# The definitions of what found code calls: for how many of the best hits, how
# many names one round looks up, how many rounds (a definition calls names too),
# and how long a round may take. Lower hits' calls are mostly beside the task.
DEFINITION_HITS = 2
MAX_DEFINITION_NAMES = 8
DEFINITION_ROUNDS = 2
DEFINITION_LOOKUP_TIMEOUT_S = 3.0
# Characters of definitions added to the found code. Five hits of at most 6,000
# characters and these leave a 16,384-token window more than
# CODING_MAX_OUTPUT_TOKENS for the reply.
MAX_DEFINITION_CHARS = 4000
NOT_LOOKED_UP = "not looked up"


class ProgramStep(BaseModel):
    """What became of the program one attempt writes, as its reader gets it.

    ``writing`` adds ``lines`` after the first ``index`` lines of the attempt's
    program. ``running`` is the whole program, not yet run or checked;
    ``passed`` and ``failed`` are how its run and check ended. ``withdrawn`` is
    a program that is never run, with the ``reason``. An attempt's program
    replaces the one before it.
    """

    attempt: int
    state: Literal["writing", "running", "passed", "failed", "withdrawn"]
    index: int = 0
    lines: List[str] = Field(default_factory=list)
    reason: str = ""


class CodingInput(AgentInput):
    task: str = Field(..., description="Coding task description")
    codebase_path: str = Field("", description="Path to codebase for context search")
    tenant_id: str = Field(..., description="Tenant identifier (required)")
    max_iterations: int = Field(5, description="Maximum plan-code-execute iterations")
    language: str = Field("python", description="Primary programming language")
    rlm: Optional[RLMOptions] = Field(
        None,
        description="RLM configuration. None=disabled, set RLMOptions to enable RLM inference for large codebases",
    )

    external_tools: List[Dict[str, Any]] = Field(
        default_factory=list, description="Client tools selecting workspace execution"
    )
    tool_results: List[Dict[str, Any]] = Field(
        default_factory=list, description="Results for the latest assistant tool calls"
    )
    assistant_tool_calls: List[Dict[str, Any]] = Field(
        default_factory=list, description="Latest tool calls being resumed"
    )
    continuation_state: Dict[str, Any] = Field(
        default_factory=dict, description="Workspace plan and consumed round count"
    )
    tool_exchange: List[Dict[str, Any]] = Field(
        default_factory=list,
        description="Tool calls and results in chronological rounds",
    )
    on_program: Annotated[Optional[Callable[[ProgramStep], None]], SkipJsonSchema()] = (
        Field(
            None,
            exclude=True,
            description=(
                "Called with each step of a sandbox run's program: its lines while "
                "they are written, then how its run and check ended"
            ),
        )
    )


class CodeChange(AgentOutput):
    file_path: str = Field(..., description="Path of created/modified file")
    content: str = Field(..., description="File content")
    change_type: str = Field("create", description="create, modify, or delete")


class ExecutionResult(AgentOutput):
    command: str = Field(..., description="Command that was executed")
    stdout: str = Field("", description="Standard output")
    stderr: str = Field("", description="Standard error")
    exit_code: int = Field(0, description="Process exit code")
    success: bool = Field(True, description="Whether execution succeeded")


class CodingOutput(AgentOutput):
    plan: str = Field("", description="Implementation plan")
    code_changes: List[Dict[str, str]] = Field(
        default_factory=list, description="List of file changes"
    )
    execution_results: List[Dict[str, Any]] = Field(
        default_factory=list, description="Sandbox execution results"
    )
    summary: str = Field("", description="Summary of what was accomplished")
    iterations_used: int = Field(0, description="Number of iterations used")
    files_modified: List[str] = Field(
        default_factory=list, description="List of modified file paths"
    )
    rlm_synthesis: Optional[str] = Field(
        None,
        description="RLM-synthesized answer from codebase context (only when RLM enabled)",
    )
    rlm_telemetry: Optional[Dict[str, Any]] = Field(
        None, description="RLM telemetry metrics for A/B testing"
    )

    pending_tool_calls: List[Dict[str, Any]] = Field(
        default_factory=list, description="Client workspace calls required to resume"
    )
    continuation_state: Dict[str, Any] = Field(
        default_factory=dict, description="Workspace plan and consumed round count"
    )
    unseen_definitions: Dict[str, str] = Field(
        default_factory=dict,
        description="Names the found code calls whose definition the agent did "
        "not see, and why",
    )
    success: bool = Field(True, description="Whether the coding step succeeded")
    error: Optional[str] = Field(None, description="Failure that prevented completion")


class CodeContext(NamedTuple):
    """The code found for a task: ``text`` for the prompt, and the names it
    calls whose definition is not in it, each with the reason."""

    text: str = ""
    unseen: Dict[str, str] = {}


class CodingDeps(AgentDeps):
    # tenant_id is enforced at CodingAgent.__init__ via require_tenant_id;
    # the None default is only here to satisfy pydantic's field ordering.
    tenant_id: Optional[str] = None
    sandbox_manager: Optional[Any] = None


class TaskPlanningSignature(dspy.Signature):
    """Plan the least code that does the task.

    The code context is what a search for the task found. It shows names, units
    and rules to follow; it is not a list of things to rebuild, and code already
    in it does not make the task done.
    """

    task: str = dspy.InputField(desc="Coding task description")
    code_context: str = dspy.InputField(
        desc="Relevant code snippets from semantic search"
    )
    language: str = dspy.InputField(desc="Primary programming language")
    carried_out_in: str = dspy.InputField(
        desc="Where the plan is carried out, and so what it can change"
    )
    plan: str = dspy.OutputField(
        desc="At most five short steps, each naming a function or file and what it "
        "does. Leave out every class, caller and feature of the code context that "
        "the task does not ask for. No code"
    )


class CodeGenerationSignature(dspy.Signature):
    """Generate code implementing the plan, and the name of the file it is saved
    as and run from.

    The file is new and runs alone, with the language's standard library only:
    nothing in the code context can be imported or changed. A method the task
    needs from it becomes a plain function; the class, file and callers it
    comes from are left out. A function the context shows keeps its logic as
    shown. One listed as not shown is unknown: decisions says its definition is
    missing and what the program's own version does. No mocks, placeholders or
    stand-ins, and every name is defined above the line that uses it. When run,
    the file does what the task asks, on a small example of its own when the
    task gives no input, and prints the result.
    """

    task: str = dspy.InputField(desc="Coding task description")
    plan: str = dspy.InputField(desc="Implementation plan")
    code_context: str = dspy.InputField(desc="Relevant existing code for reference")
    language: str = dspy.InputField(desc="Programming language")
    file_extension: str = dspy.InputField(
        desc="Extension the file name must end with, e.g. .py"
    )
    previous_error: str = dspy.InputField(
        desc="Error from previous attempt, empty if first attempt"
    )
    previous_code: str = dspy.InputField(
        desc="The program previous_error is about, to correct; empty if none"
    )
    decisions: str = dspy.OutputField(
        desc="One to four sentences settling what the plan leaves open, such as "
        "what a helper that is called but not shown must return. No code"
    )
    file_name: str = dspy.OutputField(
        desc="Bare file name the code is saved as: exactly the file name the task "
        "asks for when it names one, otherwise a short descriptive snake_case "
        "name. Only letters, digits, '_', '-' and '.'; no directory, quotes or "
        "backticks; ends with file_extension. Example: reverse_string.py"
    )
    code: str = dspy.OutputField(
        desc="The shortest complete single file that does the task: only what "
        "the task asks for and what that calls. Comments say what the code "
        "does; they never weigh options, those are settled in decisions"
    )


def _the_definition(
    candidates: List[Dict[str, Any]], caller: str
) -> tuple[Optional[Dict[str, Any]], str]:
    """The one definition a call in ``caller`` means: the one in its own file,
    else the only one the tenant has. Otherwise None and the reason."""
    if not candidates:
        return None, "not in the index"
    pool = [c for c in candidates if c["file_path"] == caller] or candidates
    different = {candidate["source_code"]: candidate for candidate in pool}
    if len(different) > 1:
        return None, f"{len(different)} different definitions in the index"
    return pool[0], ""


def _reply_room(lm: Any, messages: List[Dict[str, Any]]) -> Dict[str, int]:
    """The ``max_tokens`` a coding call asks for: what the context window has
    left beside ``messages``, up to ``CODING_MAX_OUTPUT_TOKENS`` and never less
    than the LM's own. Empty, the LM's own, when the window is not known."""
    if not isinstance(lm, BodyBoundedLM):
        return {}
    try:
        allowance = lm.prompt_allowance_for(messages)
        if allowance is None:
            return {}
        used = allowance.count_tokens(messages)
    except (ContextWindowUnavailableError, TokenCountUnavailableError) as exc:
        logger.warning("coding reply keeps the LM's own output limit: %s", exc)
        return {}
    left = allowance.budget.context_window - used
    return {
        "max_tokens": max(
            allowance.budget.reserved_output, min(CODING_MAX_OUTPUT_TOKENS, left)
        )
    }


class CodingStep(dspy.Module):
    """One LM call of a coding task, given the reply room its prompt leaves.

    With ``reasoning`` the model reasons before the outputs, under the bound
    adapter. Without, the reply is the outputs alone as plain text, and one the
    output limit cut raises ``LMReplyCutOff``: half a program is never run.
    """

    def __init__(self, signature: type[dspy.Signature], *, reasoning: bool) -> None:
        super().__init__()
        if reasoning:
            self.predict = dspy.ChainOfThought(signature).predict
            self.dspy_adapter = None
        else:
            self.predict = dspy.Predict(signature)
            self.dspy_adapter = TextFieldsAdapter()

    def forward(self, **inputs: Any) -> dspy.Prediction:
        adapter = self.dspy_adapter or dspy.settings.adapter or dspy.ChatAdapter()
        messages = adapter.format(self.predict.signature, self.predict.demos, inputs)
        room = _reply_room(dspy.settings.lm, messages)
        with dspy.context(adapter=adapter):
            return self.predict(config=room, **inputs)


class ProgramReader:
    """Hands over one attempt's program while it is being written.

    ``read`` takes the LM's reply as far as it is written and hands over the
    program's lines that are complete; a markdown fence around the program is
    no line of it, and blank lines wait for the line that follows them.
    ``finish`` takes the program the agent goes on with, so what was handed
    over is exactly that program. With no ``on_program`` nothing is.
    """

    _CODE_MARKER = "[[ ## code ## ]]"

    def __init__(
        self, attempt: int, on_program: Optional[Callable[[ProgramStep], None]]
    ) -> None:
        self._attempt = attempt
        self._on_program = on_program
        self._lines: List[str] = []

    def read(self, reply: str) -> None:
        complete = reply.split("\n")[:-1]
        start = next(
            (
                at
                for at, line in enumerate(complete)
                if line.strip() == self._CODE_MARKER
            ),
            None,
        )
        if start is None:
            return
        lines: List[str] = []
        fenced = False
        for line in complete[start + 1 :]:
            if line.strip().startswith("[[ ## "):
                break
            if line.startswith("```"):
                if lines or fenced:
                    break
                fenced = True
            elif lines:
                lines.append(line)
            elif line.strip():
                lines.append(line.lstrip())
        while lines and not lines[-1].strip():
            lines.pop()
        self._hand_over(lines)

    def finish(self, code: str) -> None:
        self._hand_over(code.split("\n"))

    def became(
        self,
        state: Literal["running", "passed", "failed", "withdrawn"],
        reason: str = "",
    ) -> None:
        """Hand over what became of the program, when any of it was."""
        if self._lines:
            self._tell(state=state, reason=reason)

    def _hand_over(self, lines: List[str]) -> None:
        shown = self._lines
        same = next(
            (at for at, pair in enumerate(zip(shown, lines)) if pair[0] != pair[1]),
            min(len(shown), len(lines)),
        )
        if lines != shown:
            self._lines = lines
            self._tell(state="writing", index=same, lines=lines[same:])

    def _tell(self, **step: Any) -> None:
        if self._on_program is not None:
            self._on_program(ProgramStep(attempt=self._attempt, **step))


_FILE_NAME_PATTERN = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,99}")


def validate_file_name(file_name: str, language: str) -> str:
    """Return ``file_name`` when it is a bare, safe file name for ``language``.

    Raises:
        ValueError: The name is empty, has directory parts or ``..``, uses a
            character outside letters, digits, ``_``, ``-`` and ``.``, starts
            with ``.`` or ``-``, or lacks the language's extension.
    """
    extension = f".{CodingAgent._ext(language)}"
    if not file_name:
        raise ValueError("file name is empty")
    if "/" in file_name or "\\" in file_name:
        raise ValueError(f"file name {file_name!r} has directory parts")
    if ".." in file_name:
        raise ValueError(f"file name {file_name!r} contains '..'")
    if not _FILE_NAME_PATTERN.fullmatch(file_name):
        raise ValueError(
            f"file name {file_name!r} must be at most 100 letters, digits, '_', "
            "'-' or '.', not starting with '.' or '-'"
        )
    if not file_name.endswith(extension):
        raise ValueError(
            f"file name {file_name!r} must end with {extension!r} for {language}"
        )
    return file_name


class WorkspaceStepSignature(dspy.Signature):
    """Choose a client workspace action, or finish when the task is complete."""

    task: str = dspy.InputField(desc="Coding task description")
    plan: str = dspy.InputField(desc="Implementation plan")
    observations: str = dspy.InputField(
        desc="Prior workspace actions and their results"
    )
    available_tools: str = dspy.InputField(
        desc="Available tool names and argument schemas"
    )
    remaining_steps: int = dspy.InputField(desc="Remaining workspace decision budget")
    tool_name: str = dspy.OutputField(desc="One advertised tool name, or finish")
    tool_args_json: str = dspy.OutputField(
        desc="JSON object of tool arguments; empty when finishing", default=""
    )
    summary: str = dspy.OutputField(
        desc="Completed work when finishing; empty when calling a tool", default=""
    )


def parse_workspace_action(
    tool_name: str,
    tool_args_json: str,
    tools: Dict[str, Dict[str, Any]],
    summary: str = "",
) -> Optional[tuple[str, Dict[str, Any]]]:
    """Return a validated action, None for finish, or raise for a failed decision.

    A finish must say what was done: a finish with a blank summary is a failed
    decision, never an answer. A tool call's arguments are a JSON object; a
    finish needs none.
    """
    name = tool_name.strip()
    if name != "finish" and name not in tools:
        raise ValueError(f"unknown tool {name!r}")
    if name == "finish":
        if not summary.strip():
            raise ValueError("finish needs a summary of the completed work")
        return None
    try:
        arguments = json.loads(tool_args_json)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"arguments for {name!r} must be valid JSON") from exc
    if not isinstance(arguments, dict):
        raise ValueError(f"arguments for {name!r} must be a JSON object")
    for required in tools[name].get("parameters", {}).get("required", []):
        if required not in arguments:
            raise ValueError(f"missing required argument {required!r} for {name!r}")
    return name, arguments


def _index_workspace_round(
    round_data: Dict[str, Any],
) -> tuple[Dict[str, Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    """Validate a complete round and index calls and results by call id."""
    calls = round_data.get("tool_calls", [])
    results = round_data.get("results", [])
    calls_by_id = {}
    for call in calls:
        call_id = call.get("id")
        if not isinstance(call_id, str) or not call_id:
            raise ValueError("Tool call requires a non-empty id")
        if call_id in calls_by_id:
            raise ValueError(f"Duplicate tool call id {call_id!r}")
        calls_by_id[call_id] = call
    results_by_id = {}
    for result in results:
        call_id = result.get("tool_call_id")
        if call_id not in calls_by_id:
            raise ValueError(f"Unmatched tool result id {call_id!r}")
        if call_id in results_by_id:
            raise ValueError(f"Duplicate tool result id {call_id!r}")
        results_by_id[call_id] = result
    missing = calls_by_id.keys() - results_by_id.keys()
    if missing:
        raise ValueError(f"Missing tool results for: {', '.join(sorted(missing))}")
    return calls_by_id, results_by_id


def format_observations(tool_exchange: List[Dict[str, Any]]) -> str:
    """Render each result beside its matching tool call, in call order."""
    lines = []
    for index, round_data in enumerate(tool_exchange, start=1):
        calls_by_id, results_by_id = _index_workspace_round(round_data)
        for call_id, call in calls_by_id.items():
            function = call["function"]
            result = results_by_id[call_id]
            lines.append(
                f"step {index}: {function['name']}({function['arguments']}) -> "
                f"{result.get('content', '')}"
            )
    return "\n".join(lines) if lines else "no workspace actions taken yet"


class OutputEvaluationSignature(dspy.Signature):
    """Evaluate whether code execution output meets the task requirements."""

    task: str = dspy.InputField(desc="Original task description")
    code_context: str = dspy.InputField(desc="Existing code the program had to follow")
    code: str = dspy.InputField(desc="Generated code")
    stdout: str = dspy.InputField(desc="Execution stdout")
    stderr: str = dspy.InputField(desc="Execution stderr")
    exit_code: int = dspy.InputField(desc="Execution exit code")
    is_successful: bool = dspy.OutputField(
        desc="True if execution output satisfies the task"
    )
    feedback: str = dspy.OutputField(
        desc="Specific feedback for improving the code if not successful",
        default="",
    )


def _ran_the_same(runs: List[Dict[str, Any]]) -> bool:
    """Whether the last two programs both ran to the end and printed the same:
    the check's objection to the first changed nothing in the second."""
    ended = [(run["exit_code"], run["stdout"], run["stderr"]) for run in runs[-2:]]
    return len(ended) == 2 and ended[0] == ended[1] and ended[0][0] == 0


class _TaskSandbox:
    """The one exclusive sandbox of a coding task, prepared from the moment
    the block is entered and destroyed when it ends, used or not.

    A sandbox takes seconds to be ready, minutes when it is cold: the wait
    runs beside the writing of the program that needs it. One that could not
    be prepared is asked for once more when the program is ready to run."""

    def __init__(self, manager: Any, tenant_id: str) -> None:
        self._manager = manager
        self._tenant_id = tenant_id
        self._lease: Any = None
        self._entering: Optional["asyncio.Task[Any]"] = None

    def _prepare(self) -> None:
        self._lease = self._manager.task_session("coding_agent", self._tenant_id)
        self._entering = asyncio.create_task(self._lease.__aenter__())

    async def __aenter__(self) -> "_TaskSandbox":
        if self._manager is not None:
            self._prepare()
        return self

    async def session(self) -> Any:
        """The sandbox's session, once it is ready.

        Raises:
            RuntimeError: the agent has no sandbox manager.
        """
        if self._entering is None:
            raise RuntimeError(
                "CodingAgent requires a SandboxManager with an "
                "available OpenShell gateway. Executing "
                "LLM-generated code without sandbox isolation is "
                "not permitted. Provide a sandbox_manager to "
                "CodingAgent or CodingDeps, or start the "
                "OpenShell gateway."
            )
        if self._entering.done() and self._entering.exception() is not None:
            logger.warning(
                "Sandbox not prepared ahead of the program: %s",
                self._entering.exception(),
            )
            self._prepare()
        return await asyncio.shield(self._entering)

    async def __aexit__(self, *exc: Any) -> None:
        entering = self._entering
        if entering is None:
            return
        # A lease still being taken gives back what it was given when it is
        # cancelled, so its end is waited for even if this wait is cancelled.
        cancelled = False
        if not entering.done():
            entering.cancel()
        while not entering.done():
            try:
                await asyncio.wait({entering})
            except asyncio.CancelledError:
                cancelled = True
        if not entering.cancelled() and entering.exception() is None:
            await self._lease.__aexit__(None, None, None)
        if cancelled:
            raise asyncio.CancelledError


class CodingAgent(
    MemoryAwareMixin,
    RLMAwareMixin,
    A2AAgent[CodingInput, CodingOutput, CodingDeps],
):
    """Plan coding work and execute it through client tools or a sandbox.

    Tenant instructions and memories enrich plans through async context injection.
    Workspace turns suspend for client results; sandbox turns generate and evaluate code.
    """

    def __init__(
        self,
        deps: CodingDeps,
        config: A2AAgentConfig | None = None,
        search_fn: Any = None,
        definitions_fn: Any = None,
        sandbox_manager: Any = None,
        config_manager=None,
    ):
        from cogniverse_core.common.tenant_utils import require_tenant_id

        # CodingDeps.tenant_id defaults to None so pydantic doesn't force
        # an order constraint; enforce the real contract here.
        require_tenant_id(deps.tenant_id, source="CodingAgent(deps.tenant_id)")

        if config is None:
            config = A2AAgentConfig(
                agent_name="coding_agent",
                agent_description="Iterative coding agent with code search and sandboxed execution",
                capabilities=["coding", "code_generation", "code_search"],
            )
        super().__init__(deps=deps, config=config)

        self._search_fn = search_fn
        self._definitions_fn = definitions_fn
        self._sandbox_manager = sandbox_manager or deps.sandbox_manager
        # Enables the RLM path (RLMAwareMixin) to route its LM through the
        # gateway for this tenant.
        self.bind_config_manager(config_manager)
        self._planner = CodingStep(TaskPlanningSignature, reasoning=False)
        self._generator = CodingStep(CodeGenerationSignature, reasoning=False)
        self._evaluator = CodingStep(OutputEvaluationSignature, reasoning=True)
        self._workspace_step = CodingStep(WorkspaceStepSignature, reasoning=True)

    async def _process_impl(self, input: CodingInput) -> CodingOutput:
        if input.external_tools:
            return await self._process_workspace(input)

        # Set tenant for memory/instructions injection and enrich the task
        # with the full context stack (instructions + learned strategies +
        # tenant memories) before planning. No-ops when memory isn't
        # initialized.
        self.set_tenant_for_context(input.tenant_id)
        enriched_task = await self.inject_context_into_prompt_async(
            input.task, input.task
        )

        # 1. Search for relevant code context
        self.emit_progress("search", "Searching for relevant code context...")
        code_context, unseen = await self._search_code_context(
            input.task, input.tenant_id
        )

        # 2. Plan implementation
        self.emit_progress("plan", "Planning implementation...")
        plan = await self._plan(
            enriched_task, code_context, input.language, SANDBOX_PROGRAM
        )

        all_code_changes: List[Dict[str, str]] = []
        all_exec_results: List[Dict[str, Any]] = []
        files_modified: List[str] = []
        previous_error = previous_code = ""
        iteration = 0
        incomplete_generations = 0
        success = False
        workspace_dir = tempfile.mkdtemp(prefix=f"coding_{uuid.uuid4().hex[:8]}_")
        try:
            async with _TaskSandbox(self._sandbox_manager, input.tenant_id) as sandbox:
                for iteration in range(1, input.max_iterations + 1):
                    self.emit_progress(
                        "generate",
                        f"Iteration {iteration}: generating code...",
                    )

                    program = ProgramReader(iteration, input.on_program)
                    try:
                        code, file_name = await self._generate_code(
                            input.task,
                            plan,
                            code_context,
                            input.language,
                            previous_error,
                            previous_code,
                            on_output=(
                                None if input.on_program is None else program.read
                            ),
                        )
                    except LMOutputIncomplete as exc:
                        incomplete_generations += 1
                        previous_code = ""
                        previous_error = (
                            "The reply was cut off at its output limit before "
                            "the program was complete. Write a shorter complete "
                            "program."
                            if isinstance(exc, LMReplyCutOff)
                            else f"The reply had no {', '.join(exc.missing_fields)}."
                        )
                        program.became(
                            "withdrawn",
                            "the reply was cut off at its output limit"
                            if isinstance(exc, LMReplyCutOff)
                            else f"the reply had no {', '.join(exc.missing_fields)}",
                        )
                        self.emit_progress(
                            "generate_failed",
                            f"Iteration {iteration}: {previous_error}",
                            data={"iteration": iteration},
                        )
                        if incomplete_generations == MAX_INCOMPLETE_GENERATIONS:
                            break
                        continue
                    previous_code = code
                    program.finish(code)
                    try:
                        validate_file_name(file_name, input.language)
                    except ValueError as exc:
                        program.became("withdrawn", str(exc))
                        self.emit_progress(
                            "generate_failed",
                            f"Iteration {iteration}: {exc}",
                            data={"iteration": iteration},
                        )
                        previous_error = f"Invalid file_name: {exc}"
                        continue

                    file_path = f"{workspace_dir}/{file_name}"
                    code_changes = [
                        {
                            "file_path": file_path,
                            "content": code,
                            "change_type": "create",
                        }
                    ]
                    all_code_changes = code_changes
                    files_modified = [file_path]

                    program.became("running")
                    self.emit_progress(
                        "execute", f"Iteration {iteration}: executing..."
                    )
                    exec_result = await self._execute_in_sandbox(
                        file_path, code, input.language, await sandbox.session()
                    )
                    all_exec_results.append(exec_result)

                    self.emit_progress(
                        "evaluate", f"Iteration {iteration}: evaluating..."
                    )
                    is_successful, feedback = await self._evaluate_output(
                        input.task,
                        code_context,
                        code,
                        exec_result.get("stdout", ""),
                        exec_result.get("stderr", ""),
                        exec_result.get("exit_code", -1),
                    )

                    if is_successful and exec_result["exit_code"] == 0:
                        success = True
                        program.became("passed")
                        self.emit_progress(
                            "done", f"Task completed in {iteration} iterations"
                        )
                        break

                    program.became("failed")
                    previous_error = (
                        f"Exit code: {exec_result.get('exit_code')}\n"
                        f"stderr: {exec_result.get('stderr', '')}\n"
                        f"Feedback: {feedback}"
                    )
                    if _ran_the_same(all_exec_results):
                        break
        finally:
            shutil.rmtree(workspace_dir)

        # 4. Synthesize summary
        self.emit_progress("summarize", "Generating summary...")
        summary = (
            f"Completed coding task in {iteration} iteration(s). "
            f"Generated {len(files_modified)} file(s). "
            f"Final execution: exit_code={all_exec_results[-1].get('exit_code', -1)}"
            if all_exec_results
            else f"Planned but no code executed after {iteration} iterations."
        )

        error = None
        if not success:
            error = (
                f"Coding task failed after {iteration} iteration(s): "
                f"{previous_error or 'No code executed'}"
            )
            summary = error
        summary += self._own_versions(all_code_changes, unseen)

        rlm_synthesis = None
        rlm_telemetry = None

        if self.should_use_rlm_for_query(input.rlm, code_context):
            self.emit_progress(
                "rlm_synthesis", "Synthesizing codebase context with RLM..."
            )
            logger.info(f"RLM enabled for coding task: {input.task[:50]}...")
            try:
                rlm_result = await asyncio.to_thread(
                    self.process_with_rlm,
                    query=input.task,
                    context=code_context,
                    rlm_options=input.rlm,
                    tenant_id=input.tenant_id,
                )
                rlm_synthesis = rlm_result.answer
                rlm_telemetry = self.get_rlm_telemetry(rlm_result, len(code_context))
                logger.info(
                    f"RLM synthesis complete: depth={rlm_result.depth_reached}, "
                    f"calls={rlm_result.total_calls}, latency={rlm_result.latency_ms:.0f}ms"
                )
            except Exception as e:
                logger.error(f"RLM processing failed: {e}")
                rlm_telemetry = {
                    "rlm_enabled": False,
                    "rlm_attempted": True,
                    "rlm_error": str(e),
                }

        return CodingOutput(
            plan=plan,
            success=success,
            error=error,
            code_changes=all_code_changes,
            execution_results=all_exec_results,
            summary=summary,
            iterations_used=iteration,
            files_modified=files_modified,
            unseen_definitions=unseen,
            rlm_synthesis=rlm_synthesis,
            rlm_telemetry=rlm_telemetry,
        )

    async def _process_workspace(self, input: CodingInput) -> CodingOutput:
        """Suspend for client tools, with bounded retries for invalid decisions."""
        self.set_tenant_for_context(input.tenant_id)
        enriched_task = await self.inject_context_into_prompt_async(
            input.task, input.task
        )
        exchanges = list(input.tool_exchange)
        if input.assistant_tool_calls or input.tool_results:
            latest = {
                "tool_calls": input.assistant_tool_calls,
                "results": input.tool_results,
            }
            latest_calls, latest_results = _index_workspace_round(latest)
            if exchanges:
                recorded_calls, recorded_results = _index_workspace_round(exchanges[-1])
                if latest_calls.keys() == recorded_calls.keys():
                    if (
                        latest_calls != recorded_calls
                        or latest_results != recorded_results
                    ):
                        raise ValueError(
                            "Latest tool replay conflicts with recorded round"
                        )
                else:
                    exchanges.append(latest)
            else:
                exchanges.append(latest)
        observations = format_observations(exchanges)
        state = input.continuation_state
        step = state.get("step", len(exchanges))
        if not isinstance(step, int) or isinstance(step, bool) or step < 0:
            raise ValueError("Workspace step must be a non-negative integer")
        step = max(step, len(exchanges))
        plan = str(state.get("plan", ""))
        budget = WORKSPACE_MAX_ROUNDS
        if "max_iterations" in input.model_fields_set:
            budget = min(input.max_iterations, WORKSPACE_MAX_ROUNDS)
        if step >= budget:
            return CodingOutput(
                plan=plan,
                iterations_used=step,
                success=False,
                error=f"Workspace round limit reached ({budget})",
            )
        unseen: Dict[str, str] = {}
        if not plan:
            self.emit_progress("plan", "Planning workspace actions...")
            code_context, unseen = await self._search_code_context(
                input.task, input.tenant_id
            )
            plan = await self._plan(
                enriched_task, code_context, input.language, CLIENT_WORKSPACE
            )
        tools = {
            tool["function"]["name"]: tool["function"] for tool in input.external_tools
        }
        descriptions = json.dumps(list(tools.values()))
        attempts = min(WORKSPACE_ACTION_MAX_ATTEMPTS, budget - step)
        for attempt in range(1, attempts + 1):
            self.emit_progress(
                "step", f"Choosing workspace action {step + 1}/{budget}..."
            )
            decision = await self.call_dspy(
                self._workspace_step,
                output_field="tool_name",
                task=enriched_task,
                plan=plan,
                observations=observations,
                available_tools=f"{descriptions}; finish: task is complete",
                remaining_steps=budget - step,
            )
            step += 1
            try:
                action = parse_workspace_action(
                    str(getattr(decision, "tool_name", "")),
                    getattr(decision, "tool_args_json", ""),
                    tools,
                    str(getattr(decision, "summary", "") or ""),
                )
            except ValueError as exc:
                self.emit_progress("step_failed", str(exc), data={"step": step})
                if attempt == attempts:
                    return CodingOutput(
                        plan=plan,
                        iterations_used=step,
                        success=False,
                        error=f"Invalid workspace action after {attempt} attempt(s): {exc}",
                        unseen_definitions=unseen,
                    )
                observations += f"\nstep {step} failed: {exc}"
                continue
            if action is None:
                summary = str(getattr(decision, "summary", "") or "").strip()
                return CodingOutput(
                    plan=plan,
                    summary=summary,
                    iterations_used=step,
                    unseen_definitions=unseen,
                )
            name, arguments = action
            return CodingOutput(
                plan=plan,
                pending_tool_calls=[
                    {
                        "id": f"call_{uuid.uuid4().hex[:12]}",
                        "name": name,
                        "arguments": arguments,
                    }
                ],
                continuation_state={"mode": "workspace", "plan": plan, "step": step},
                iterations_used=step,
                unseen_definitions=unseen,
            )
        raise ValueError("Workspace decision budget must be positive")

    async def _search_code_context(self, task: str, tenant_id: str) -> CodeContext:
        """The top five code hits for ``task`` as ``# <file_path> :: <chunk>``
        headers over their source, read from the code schema's fields, then the
        definitions they call, then the names whose definition is not shown."""
        if not self._search_fn:
            logger.info("No search_fn provided, proceeding without code context")
            return CodeContext()

        results = await self._search_fn(query=task, tenant_id=tenant_id)
        shown = [r["metadata"] for r in results[:5]]
        definitions, unseen = await self._called_definitions(shown, tenant_id)

        context_parts = []
        for metadata in shown + definitions:
            header = f"# {metadata['file_path']}"
            if metadata.get("chunk_name"):
                header += f" :: {metadata['chunk_name']}"
            context_parts.append(f"{header}\n{metadata['source_code']}")
        missing = [name for name, why in unseen.items() if why != NOT_LOOKED_UP]
        if missing:
            context_parts.append(
                "# Called above, definition not shown: " + ", ".join(missing)
            )
        return CodeContext("\n\n---\n\n".join(context_parts), unseen)

    async def _called_definitions(
        self, shown: List[Dict[str, Any]], tenant_id: str
    ) -> tuple[List[Dict[str, Any]], Dict[str, str]]:
        """The tenant's indexed definitions of what the best of ``shown``
        call, and the names any of them calls that are left without one, each
        with the reason. A lookup that fails is such a reason; it never fails
        the task."""
        definitions: List[Dict[str, Any]] = []
        unseen: Dict[str, str] = {}
        if not self._definitions_fn:
            return definitions, unseen
        room = MAX_DEFINITION_CHARS
        have = {metadata.get("chunk_name") for metadata in shown}
        for metadata in shown[DEFINITION_HITS:]:
            names = code_names(metadata["source_code"], metadata["file_path"])
            for name in names.unresolved:
                if name not in have:
                    unseen[name] = NOT_LOOKED_UP
        reading = shown[:DEFINITION_HITS]
        for names_left in [MAX_DEFINITION_NAMES] * DEFINITION_ROUNDS + [0]:
            callers: Dict[str, str] = {}
            for metadata in reading:
                names = code_names(metadata["source_code"], metadata["file_path"])
                for name in names.unresolved:
                    if name not in have and unseen.get(name, NOT_LOOKED_UP) == (
                        NOT_LOOKED_UP
                    ):
                        callers.setdefault(name, metadata["file_path"])
            wanted = list(callers)[:names_left]
            unseen.update(dict.fromkeys(list(callers)[len(wanted) :], NOT_LOOKED_UP))
            if not wanted:
                break
            try:
                found = await asyncio.wait_for(
                    self._definitions_fn(
                        names=wanted,
                        file_paths=sorted({m["file_path"] for m in shown}),
                        tenant_id=tenant_id,
                    ),
                    DEFINITION_LOOKUP_TIMEOUT_S,
                )
            except Exception as exc:
                reason = f"lookup failed: {type(exc).__name__}"
                logger.warning(
                    "Definitions of %s for tenant %s not looked up: %s: %s",
                    ", ".join(wanted),
                    tenant_id,
                    type(exc).__name__,
                    exc,
                )
                self.emit_progress("definitions_failed", reason, data={"names": wanted})
                unseen.update(dict.fromkeys(wanted, reason))
                break
            reading = []
            for name in wanted:
                definition, reason = _the_definition(found[name], callers[name])
                if definition and len(definition["source_code"]) > room:
                    definition, reason = None, "too long to show"
                if definition is None:
                    unseen[name] = reason
                    continue
                unseen.pop(name, None)
                room -= len(definition["source_code"])
                have.add(name)
                reading.append(definition)
            definitions += reading
        return definitions, unseen

    @staticmethod
    def _own_versions(changes: List[Dict[str, str]], unseen: Dict[str, str]) -> str:
        """What the reply says about names the program defines itself because
        their definition in the user's code was not seen."""
        defined = {
            name.strip("_")
            for change in changes
            for name in code_names(change["content"], change["file_path"]).defined
        }
        own = [
            f"{name} ({reason})"
            for name, reason in unseen.items()
            if name.strip("_") in defined
        ]
        if not own:
            return ""
        return (
            "\n\nThe existing code calls these, but their definitions were not seen, "
            f"so the program has its own version: {', '.join(own)}."
        )

    async def _plan(
        self, task: str, code_context: str, language: str, carried_out_in: str
    ) -> str:
        """Create implementation plan via DSPy."""
        result = await self.call_dspy(
            self._planner,
            output_field="plan",
            task=task,
            code_context=code_context or NO_CODE_CONTEXT,
            language=language,
            carried_out_in=carried_out_in,
        )
        return str(result.plan)

    async def _generate_code(
        self,
        task: str,
        plan: str,
        code_context: str,
        language: str,
        previous_error: str,
        previous_code: str,
        on_output: Optional[Callable[[str], None]] = None,
    ) -> tuple[str, str]:
        """Generate code and the file name it is saved as. ``on_output`` gets
        the reply as far as it is written (``call_dspy``)."""
        result = await self.call_dspy(
            self._generator,
            output_field="code",
            on_output=on_output,
            task=task,
            plan=plan,
            code_context=code_context or NO_CODE_CONTEXT,
            language=language,
            file_extension=f".{self._ext(language)}",
            previous_error=previous_error or "First attempt.",
            previous_code=previous_code or "None.",
        )
        code = self._strip_markdown_fences(str(result.code))
        file_name = str(result.file_name).strip()
        return code, file_name

    async def _execute_in_sandbox(
        self,
        file_path: str,
        code: str,
        language: str,
        session: Any,
    ) -> Dict[str, Any]:
        """Write and execute within the task's exclusive sandbox session."""
        quoted_path = shlex.quote(file_path)
        run_cmd = self._default_run_command(quoted_path, language)

        # Write code inside the sandbox via exec, not on the host filesystem
        write_cmd = (
            f"mkdir -p $(dirname {quoted_path}) && "
            f"cat > {quoted_path} << 'SANDBOX_CODE_EOF'\n{code}\nSANDBOX_CODE_EOF"
        )
        write_result = await session.exec(
            command=["sh", "-c", write_cmd],
            timeout_seconds=30,
        )

        if write_result["exit_code"] != 0:
            return {**write_result, "command": write_cmd, "success": False}

        result = await session.exec(
            command=["sh", "-c", run_cmd],
            timeout_seconds=300,
        )
        if result is None:
            raise RuntimeError(
                "Sandbox exec returned None — sandbox session may have failed. "
                "Check OpenShell gateway logs."
            )
        result["command"] = run_cmd
        result["success"] = result.get("exit_code", -1) == 0
        return result

    async def _evaluate_output(
        self,
        task: str,
        code_context: str,
        code: str,
        stdout: str,
        stderr: str,
        exit_code: int,
    ) -> tuple[bool, str]:
        """Evaluate execution output via DSPy, against the existing code the
        writer was shown."""
        result = await self.call_dspy(
            self._evaluator,
            output_field="feedback",
            task=task,
            code_context=code_context or NO_CODE_CONTEXT,
            code=code,
            stdout=stdout[:2000],
            stderr=stderr[:2000],
            exit_code=exit_code,
        )
        is_successful = bool(result.is_successful)
        feedback = str(result.feedback)
        return is_successful, feedback

    @staticmethod
    def _strip_markdown_fences(code: str) -> str:
        """Strip markdown code fences (```python ... ```) from LLM output."""
        stripped = re.sub(r"^```[a-zA-Z]*\n?", "", code.strip())
        stripped = re.sub(r"\n?```$", "", stripped.strip())
        return stripped.strip()

    @staticmethod
    def _ext(language: str) -> str:
        """Return file extension for language."""
        return {
            "python": "py",
            "javascript": "js",
            "typescript": "ts",
            "go": "go",
        }.get(language, "py")

    @staticmethod
    def _default_run_command(file_path: str, language: str) -> str:
        """Return default run command for language."""
        return {
            "python": f"python {file_path}",
            "javascript": f"node {file_path}",
            "typescript": f"npx ts-node {file_path}",
            "go": f"go run {file_path}",
        }.get(language, f"python {file_path}")
