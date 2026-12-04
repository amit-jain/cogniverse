"""How a written answer's sentences are put to the router service beside the
sources they cite, and which come back unsupported."""

import pytest

from cogniverse_agents.answer_support import support_texts, unsupported_sentences
from cogniverse_core.common.models.model_loaders import (
    GLICLASS_MAX_CHARS_PER_REQUEST,
)
from cogniverse_core.common.router_vocabulary import (
    SUPPORT_CRITERIA,
    SUPPORT_INSTRUCTION,
)

pytestmark = [pytest.mark.unit, pytest.mark.ci_fast]

YES = {"supported": 0.8, "unsupported": 0.2}
NO = {"supported": 0.3, "unsupported": 0.7}


class _Service:
    """Answers ``YES`` for a text holding a marker of ``supports``."""

    def __init__(self, supports=()):
        self.supports = supports
        self.calls = []

    def classify(self, texts, instruction, labels):
        self.calls.append((list(texts), instruction, labels))
        return [YES if any(m in t for m in self.supports) else NO for t in texts]


def test_a_source_that_fits_is_read_in_one_text():
    assert support_texts("It rained.", "Rain fell all day.") == [
        "Claim: It rained.\nSource: Rain fell all day."
    ]


def test_a_long_source_is_read_in_windows_sharing_half_their_length():
    claim = "c" * 1984
    # "Claim: " + claim + "\nSource: " is 2000 characters, leaving 2000.
    source = "".join(str(i % 10) for i in range(4500))

    texts = support_texts(claim, source)

    prefix = f"Claim: {claim}\nSource: "
    assert texts == [
        prefix + source[0:2000],
        prefix + source[1000:3000],
        prefix + source[2000:4000],
        prefix + source[3000:4500],
    ]
    assert max(len(t) for t in texts) == GLICLASS_MAX_CHARS_PER_REQUEST == 4000


def test_a_source_of_exactly_the_room_left_is_one_text():
    claim = "c" * 1984

    assert support_texts(claim, "s" * 2000) == [
        f"Claim: {claim}\nSource: " + "s" * 2000
    ]


def test_a_sentence_leaving_no_room_for_a_source_is_refused():
    with pytest.raises(ValueError) as raised:
        support_texts("c" * 3983, "source")

    assert str(raised.value) == (
        "a sentence of 3983 characters leaves no room for its source in a "
        "request of 4000"
    )


def test_each_sentence_is_asked_with_each_source_it_cites_in_one_call():
    service = _Service(supports=("Source: beta",))

    unsupported = unsupported_sentences(
        service,
        [
            ("one", ["alpha", "beta"]),
            ("two", ["alpha"]),
            ("three", ["beta"]),
        ],
    )

    assert service.calls == [
        (
            [
                "Claim: one\nSource: alpha",
                "Claim: one\nSource: beta",
                "Claim: two\nSource: alpha",
                "Claim: three\nSource: beta",
            ],
            SUPPORT_INSTRUCTION,
            SUPPORT_CRITERIA,
        )
    ]
    assert unsupported == ["two"]


def test_a_sentence_supported_only_in_a_later_window_is_supported():
    claim = "c" * 1984
    source = "a" * 3000 + "MARK" + "b" * 500
    service = _Service(supports=("MARK",))

    assert unsupported_sentences(service, [(claim, [source])]) == []
    assert [("MARK" in text) for text in service.calls[0][0]] == [False, False, True]


def test_sentences_citing_nothing_or_only_empty_items_are_unsupported_unasked():
    service = _Service(supports=("Source:",))

    unsupported = unsupported_sentences(
        service, [("bare", []), ("blank", ["", "  \n"])]
    )

    assert service.calls == []
    assert unsupported == ["bare", "blank"]


def test_an_even_score_is_unsupported():
    class _Even:
        def classify(self, texts, instruction, labels):
            return [{"supported": 0.5, "unsupported": 0.5} for _ in texts]

    assert unsupported_sentences(_Even(), [("one", ["alpha"])]) == ["one"]


def test_a_service_failure_raises():
    class _Down:
        def classify(self, texts, instruction, labels):
            raise ConnectionError("router service unreachable")

    with pytest.raises(ConnectionError) as raised:
        unsupported_sentences(_Down(), [("one", ["alpha"])])

    assert str(raised.value) == "router service unreachable"
