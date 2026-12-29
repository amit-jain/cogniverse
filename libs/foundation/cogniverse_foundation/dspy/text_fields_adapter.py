"""Output fields as plain text between markers, for values JSON damages.

A program written inside a JSON string is escaped as it is written, and a
model that loses count of the quotes writes one that does not parse. Here the
value is the text itself.
"""

from __future__ import annotations

from typing import Any

from dspy.adapters.chat_adapter import ChatAdapter
from dspy.signatures.signature import Signature
from dspy.utils.exceptions import AdapterParseError

from cogniverse_foundation.dspy.lenient_json_adapter import LMOutputIncomplete

COMPLETED_MARKER = "[[ ## completed ## ]]"


class LMReplyCutOff(LMOutputIncomplete):
    """The LM's reply ends before its closing marker: it ran into its output
    limit. The fields it did write may be cut too, so none is kept."""


class TextFieldsAdapter(ChatAdapter):
    """``ChatAdapter`` whose reply holds the output fields and nothing else.

    The reply's form is shown with the outputs alone: shown with the inputs
    too, as ``ChatAdapter`` does, a model repeats a long prompt before it
    answers. A reply without the closing marker raises ``LMReplyCutOff``; no
    reply is asked for again as JSON.
    """

    def __init__(self) -> None:
        super().__init__(use_json_adapter_fallback=False)

    def format_field_structure(self, signature: type[Signature]) -> str:
        fields = "\n\n".join(
            f"[[ ## {name} ## ]]\n{{{name}}}" for name in signature.output_fields
        )
        return (
            "Write your reply in exactly this form, with nothing before, between "
            "or after, and each field's value as plain text:\n\n"
            f"{fields}\n\n{COMPLETED_MARKER}"
        )

    def parse(self, signature: type[Signature], completion: str) -> dict[str, Any]:
        if not any(
            line.strip() == COMPLETED_MARKER for line in completion.splitlines()
        ):
            raise LMReplyCutOff(
                adapter_name=type(self).__name__,
                signature=signature,
                lm_response=completion,
                missing_fields=signature.output_fields,
                parsed_result={},
            )
        try:
            fields = super().parse(signature, completion)
        except AdapterParseError as exc:
            fields = exc.parsed_result or {}
        missing = [
            name for name in signature.output_fields if not str(fields.get(name, ""))
        ]
        if missing:
            raise LMOutputIncomplete(
                adapter_name=type(self).__name__,
                signature=signature,
                lm_response=completion,
                missing_fields=missing,
                parsed_result=fields,
            )
        return fields
