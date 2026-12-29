"""``TextFieldsAdapter``: fields as plain text, whole or refused."""

from __future__ import annotations

import dspy
import pytest

from cogniverse_foundation.dspy import (
    LMOutputIncomplete,
    LMReplyCutOff,
    TextFieldsAdapter,
)


class ProgramSignature(dspy.Signature):
    """Write a program."""

    task: str = dspy.InputField()
    code: str = dspy.OutputField()
    file_name: str = dspy.OutputField()


CODE = (
    "def braces(x):\n"
    '    """Quotes ``x``, as {"open": "{"}."""\n'
    '    return re.sub(r"\\d+\\n", "", x) + "\\""'
)
FIELDS = {"code": CODE, "file_name": "braces.py"}
WHOLE = (
    f"[[ ## code ## ]]\n{CODE}\n\n[[ ## file_name ## ]]\nbraces.py\n\n"
    "[[ ## completed ## ]]"
)


def test_the_request_shows_the_replys_form_without_the_inputs():
    system, user = TextFieldsAdapter().format(ProgramSignature, [], {"task": "braces"})

    assert (
        "Write your reply in exactly this form, with nothing before, between or "
        "after, and each field's value as plain text:\n\n"
        "[[ ## code ## ]]\n{code}\n\n[[ ## file_name ## ]]\n{file_name}\n\n"
        "[[ ## completed ## ]]"
    ) in system["content"]
    assert "[[ ## task ## ]]" not in system["content"]
    assert user["content"].startswith("[[ ## task ## ]]\nbraces\n")


@pytest.mark.parametrize(
    "reply", [WHOLE, f"{WHOLE}\n", f"Sure.\n{WHOLE}\nDone."], ids=["bare", "nl", "said"]
)
def test_a_program_is_read_as_it_was_written(reply):
    assert TextFieldsAdapter().parse(ProgramSignature, reply) == FIELDS


@pytest.mark.parametrize("length", range(len(WHOLE)))
def test_a_reply_cut_anywhere_is_refused_whole(length):
    with pytest.raises(LMReplyCutOff) as raised:
        TextFieldsAdapter().parse(ProgramSignature, WHOLE[:length])

    assert raised.value.missing_fields == ("code", "file_name")
    assert raised.value.parsed_result == {}
    assert raised.value.lm_response == WHOLE[:length]


@pytest.mark.parametrize(
    ("reply", "missing"),
    [
        ("[[ ## code ## ]]\nx = 1\n[[ ## completed ## ]]", ("file_name",)),
        (
            "[[ ## code ## ]]\n\n[[ ## file_name ## ]]\na.py\n[[ ## completed ## ]]",
            ("code",),
        ),
        ("I cannot do that.\n[[ ## completed ## ]]", ("code", "file_name")),
    ],
    ids=["absent", "blank", "prose"],
)
def test_a_finished_reply_without_a_field_is_incomplete_not_cut(reply, missing):
    with pytest.raises(LMOutputIncomplete) as raised:
        TextFieldsAdapter().parse(ProgramSignature, reply)

    assert type(raised.value) is LMOutputIncomplete
    assert raised.value.missing_fields == missing
