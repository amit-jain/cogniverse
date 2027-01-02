"""A program is handed over in whole lines while the model writes it, and what
was handed over is the program the agent goes on with."""

from __future__ import annotations

import pytest

from cogniverse_agents.coding_agent import CodingAgent, CodingInput, ProgramReader

pytestmark = [pytest.mark.unit, pytest.mark.ci_fast]

HEAD = (
    "[[ ## decisions ## ]]\nPrint it.\n\n[[ ## file_name ## ]]\nport.py\n\n"
    "[[ ## code ## ]]\n"
)
TAIL = "\n\n[[ ## completed ## ]]"
PROGRAM = "import os\n\n\ndef port():\n    return 8090\n\nprint(port())"


def _read(reply: str, chunk: int = 1, finish: bool = True) -> tuple[list, list]:
    """The steps handed over for ``reply`` arriving ``chunk`` characters at a
    time, and the lines a reader that applies them holds."""
    steps: list = []
    reader = ProgramReader(1, steps.append)
    for end in range(chunk, len(reply) + chunk, chunk):
        reader.read(reply[:end])
    if finish:
        code = reply.split("[[ ## code ## ]]\n")[1].split("\n\n[[ ## completed")[0]
        reader.finish(CodingAgent._strip_markdown_fences(code))
    lines: list = []
    for step in steps:
        lines = [*lines[: step.index], *step.lines]
    return [(step.index, step.lines) for step in steps], lines


WHOLE_LINES = [
    (0, ["import os"]),
    (1, ["", "", "def port():"]),
    (4, ["    return 8090"]),
    (5, ["", "print(port())"]),
]


@pytest.mark.parametrize("chunk", [1, 7])
@pytest.mark.parametrize(
    "opens, closes",
    [("", ""), ("```python\n", "\n```"), ("```\n", "\n```"), ("\n\n", "\n\n")],
    ids=["bare", "named fence", "fence", "blank lines around"],
)
def test_each_line_is_handed_over_once_it_is_complete(chunk, opens, closes):
    steps, lines = _read(f"{HEAD}{opens}{PROGRAM}{closes}{TAIL}", chunk)

    assert steps == WHOLE_LINES
    assert "\n".join(lines) == PROGRAM


def test_a_line_waits_until_it_is_complete():
    steps, _ = _read(f"{HEAD}import os\nprint(os.getc", finish=False)

    assert steps == [(0, ["import os"])]


def test_nothing_before_the_program_is_handed_over():
    steps, _ = _read(HEAD + "import os", finish=False)

    assert steps == []


def test_words_after_the_closing_fence_wait_for_the_program_the_agent_keeps():
    """The agent keeps them, so the program it runs has them: they come with
    it, not as lines being written."""
    reply = f"{HEAD}```python\nprint(1)\n```\nIt prints 1.\n"
    assert _read(reply, finish=False)[0] == [(0, ["print(1)"])]
    assert _read(reply + TAIL)[1] == ["print(1)", "```", "It prints 1."]


def test_a_program_that_turns_out_different_is_corrected_from_where_it_differs():
    steps: list = []
    reader = ProgramReader(3, steps.append)
    reader.read(f"{HEAD}a = 1\nb = 2  \nc = 3\n")
    reader.finish("a = 1\nb = 2")

    assert [step.model_dump() for step in steps] == [
        {
            "attempt": 3,
            "state": "writing",
            "index": index,
            "lines": lines,
            "reason": "",
        }
        for index, lines in ((0, ["a = 1", "b = 2  ", "c = 3"]), (1, ["b = 2"]))
    ]


def test_what_became_of_a_program_is_told_only_when_some_of_it_was_shown():
    steps: list = []
    unseen = ProgramReader(1, steps.append)
    unseen.became("withdrawn", "cut off")
    assert steps == []

    seen = ProgramReader(2, steps.append)
    seen.finish("print(1)")
    seen.became("running")
    seen.became("failed")
    assert [(step.attempt, step.state, step.lines) for step in steps] == [
        (2, "writing", ["print(1)"]),
        (2, "running", []),
        (2, "failed", []),
    ]


def test_the_callback_is_no_part_of_the_serialized_input_or_its_schema():
    given = CodingInput(task="t", tenant_id="acme:prod", on_program=lambda step: None)

    assert "on_program" not in given.model_dump()
    assert "on_program" not in CodingInput.model_json_schema()["properties"]
