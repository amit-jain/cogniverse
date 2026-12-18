"""Chunked Whisper transcription: the server's cut points, each chunk's text from
a json answer timed by a verbose_json answer, and no empty or looping answer
accepted."""

from __future__ import annotations

import io
import json
import logging
import math
import re
import subprocess
import threading
import wave
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest
import requests

from cogniverse_core.common.models import whisper_transcription
from cogniverse_core.common.models.model_loaders import RemoteWhisperLoader
from cogniverse_core.common.models.voice_detection import VoiceDetectionError
from cogniverse_core.common.models.whisper_transcription import (
    FALLBACK_TEMPERATURES,
    GARBLED_COMPRESSION_RATIO,
    NON_SPEECH_AVG_LOGPROB,
    PHRASE_WINDOW_S,
    SAMPLING_SEED,
    TRANSCRIBE_ATTEMPTS,
    AudioChunk,
    ChunkTranscript,
    EmptyTranscriptError,
    GarbledTranscriptError,
    VoiceHeard,
    align_text,
    clamp_to_duration,
    compression_ratio,
    decode_audio,
    lenient_chunk_answer,
    loudest_frame_dbfs,
    pcm16_wav_samples,
    phrase_windows,
    reaches_chunk_end,
    repeated_speech,
    response_format,
    sampling_fields,
    segments_avg_logprob,
    speech_words,
    split_for_whisper,
    transcribe_in_chunks,
    wav_bytes,
    word_agreement,
)
from cogniverse_foundation.inference_specs import VLLM_IMAGE_TAG
from tests.utils.voice_detection_http import MEASURES, ScriptedVoiceDetector

pytestmark = [pytest.mark.unit, pytest.mark.ci_fast]

RATE = 16000
LOGGER = logging.getLogger("whisper-transcription-test")
RECORDED = Path(__file__).parent / "fixtures" / "vllm_whisper_chunk_answers.json"
# A json answer looping on one phrase, as the servers answer some chunks.
LOOP = " Go! Stop cooking in your safe!" * 30
# A decode loop takes a different shape each time it is sampled: one loop per
# fallback temperature, no two on the same phrase.
LOOPS = tuple(
    f" {phrase}" * 60
    for phrase in (
        "Go!",
        "Stop cooking!",
        "In your safe!",
        "Over there!",
        "Not again!",
        "Run for it!",
    )
)


def _noise(seconds: float, seed: int = 0) -> np.ndarray:
    return _noise_samples(round(seconds * RATE), seed)


def _noise_samples(count: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(-1000, 1000, count, dtype=np.int16)


def _segments(*spans: tuple[float, float, str]) -> list[dict]:
    return [{"start": start, "end": end, "text": text} for start, end, text in spans]


class _Server:
    """Answers each chunk's two requests from scripts and records every request.

    ``timed[i]`` lists chunk ``i``'s verbose_json answers, each a list of
    ``(start, end, text)`` segments; ``text[i]`` lists its json answers. A
    verbose_json answer names ``language``; a json answer names none.
    """

    def __init__(
        self,
        timed: dict[int, list[list[tuple[float, float, str]]]],
        text: dict[int, list[str]],
        language: str = "en",
    ):
        self.timed = {index: list(answers) for index, answers in timed.items()}
        self.text = {index: list(answers) for index, answers in text.items()}
        self.language = language
        self.requests: list[tuple[int, str | None, str, float]] = []

    def __call__(
        self,
        chunk: AudioChunk,
        language: str | None,
        timestamps: bool,
        temperature: float = 0.0,
    ) -> ChunkTranscript:
        self.requests.append(
            (chunk.index, language, response_format(timestamps), temperature)
        )
        if timestamps:
            spans = self.timed[chunk.index].pop(0)
            return ChunkTranscript(
                text=" ".join(text for _, _, text in spans),
                language=self.language,
                segments=_segments(*spans),
            )
        return ChunkTranscript(
            text=self.text[chunk.index].pop(0), language=None, segments=[]
        )


class _Hears:
    """A voice detector answering chunk ``i`` with ``levels[i]``, clear speech
    for a chunk it does not name, and recording every chunk it is asked."""

    def __init__(self, levels: dict[int, str] | None = None):
        self.levels = dict(levels or {})
        self.asked: list[int] = []

    def __call__(self, chunk: AudioChunk) -> VoiceHeard:
        self.asked.append(chunk.index)
        level = self.levels.get(chunk.index, "speech")
        return VoiceHeard(level, *MEASURES[level])


def _heard(chunks: list[AudioChunk], levels: dict[int, str] | None = None) -> list:
    """The ``voice_chunks`` records of a transcript of ``chunks`` heard as ``levels``."""
    return [
        {
            "chunk_index": chunk.index,
            "start_s": chunk.start_s,
            "end_s": chunk.end_s,
            "heard": (levels or {}).get(chunk.index, "speech"),
        }
        for chunk in chunks
    ]


def _transcribe(
    audio: np.ndarray,
    server,
    language: str | None = "en",
    *,
    levels: dict[int, str] | None = None,
    drop_garbled: bool = False,
) -> dict:
    return transcribe_in_chunks(
        audio,
        server,
        _Hears(levels),
        language=language,
        source="clip.wav",
        logger=LOGGER,
        drop_garbled=drop_garbled,
    )


def test_audio_up_to_thirty_seconds_is_one_chunk():
    whole = _noise(30.0)
    assert [
        (c.index, c.start_sample, len(c.samples)) for c in split_for_whisper(whole)
    ] == [(0, 0, 480000)]
    longer = _noise_samples(480001)
    longer[465600:467200] = 0
    assert [
        (c.index, c.start_sample, len(c.samples)) for c in split_for_whisper(longer)
    ] == [(0, 0, 465600), (1, 465600, 14401)]


def test_each_cut_is_the_quietest_tenth_of_a_second_in_the_chunks_last_second():
    audio = _noise(75.0)
    # Chunk 0 searches 29.0-30.0 s in 0.1 s windows; chunk 1, which starts at
    # the first cut, searches the second before 30 s later.
    audio[472000:473600] = 0
    audio[939200:940800] = 0

    chunks = split_for_whisper(audio)

    assert [(c.index, c.start_sample, len(c.samples)) for c in chunks] == [
        (0, 0, 472000),
        (1, 472000, 467200),
        (2, 939200, 260800),
    ]
    assert np.array_equal(np.concatenate([c.samples for c in chunks]), audio)
    assert [(c.start_s, c.end_s) for c in chunks] == [
        (0.0, 29.5),
        (29.5, 58.7),
        (58.7, 75.0),
    ]


def test_the_loudest_frame_decides_whether_a_chunk_carries_sound():
    silent = np.zeros(RATE, dtype=np.int16)
    square = np.tile(np.array([16384, -16384], dtype=np.int16), RATE // 2)
    faint = silent.copy()
    faint[8000:8400] = 33  # one 25 ms frame at -59.9 dBFS
    fainter = silent.copy()
    fainter[8000:8400] = 32  # -60.2 dBFS

    assert loudest_frame_dbfs(silent) == -math.inf
    assert loudest_frame_dbfs(square) == pytest.approx(-6.0206, abs=1e-4)
    assert [
        AudioChunk(0, 0, samples).carries_sound
        for samples in (silent, faint, fainter, square)
    ] == [False, True, False, True]


def test_wav_round_trip_keeps_every_sample():
    audio = _noise(1.25)
    assert np.array_equal(pcm16_wav_samples(wav_bytes(audio)), audio)


def test_a_wav_that_is_not_16k_mono_pcm16_is_refused():
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as writer:
        writer.setnchannels(2)
        writer.setsampwidth(2)
        writer.setframerate(44100)
        writer.writeframes(b"\x00" * 400)
    with pytest.raises(ValueError) as caught:
        pcm16_wav_samples(buffer.getvalue())
    assert str(caught.value) == (
        "expected 16 kHz mono PCM16 WAV, got 2 channel(s), 16-bit, 44100 Hz"
    )


def test_decode_resamples_a_container_to_16k_mono(tmp_path):
    source = tmp_path / "stereo.m4a"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=2:sample_rate=44100",
            "-ac",
            "2",
            "-c:a",
            "aac",
            str(source),
        ],
        check=True,
        capture_output=True,
    )

    samples = decode_audio(source)

    assert samples.dtype == np.int16
    # AAC frames pad the stream; the decoded length is the 2 s plus at most one
    # 1024-sample frame of priming at the source rate.
    assert 32000 <= len(samples) <= 32000 + math.ceil(1024 * RATE / 44100) + 1
    # ffmpeg's sine is 1/8 full scale (-21.1 dBFS RMS per channel); the
    # stereo-to-mono downmix measures -23.95 dBFS.
    assert loudest_frame_dbfs(samples) == pytest.approx(-23.95, abs=0.05)


def test_a_file_without_audio_is_refused(tmp_path):
    video = tmp_path / "mute.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=blue:s=64x64:r=5:d=1",
            "-c:v",
            "libx264",
            str(video),
        ],
        check=True,
        capture_output=True,
    )
    with pytest.raises(ValueError) as caught:
        decode_audio(video)
    assert str(caught.value) == f"{video}: no audio stream present"


def test_the_split_mirrors_the_servers_chunk_bounds():
    assert (
        whisper_transcription.CHUNK_SECONDS,
        whisper_transcription.SPLIT_SEARCH_SECONDS,
        whisper_transcription.SPLIT_WINDOW_SAMPLES,
        whisper_transcription.WHISPER_SAMPLE_RATE,
    ) == (30, 1, 1600, 16000)


def test_path_type_is_accepted(tmp_path):
    wav = tmp_path / "tone.wav"
    wav.write_bytes(wav_bytes(_noise(0.5)))
    assert len(decode_audio(Path(wav))) == 8000


def test_each_chunk_is_asked_timed_then_untimed_and_keeps_the_json_text():
    audio = _noise(75.0)
    audio[472000:473600] = 0
    audio[939200:940800] = 0
    server = _Server(
        timed={
            0: [[(0.5, 1.5, " one")]],
            1: [[(0.5, 1.5, " two three")]],
            2: [[(0.5, 1.5, " four")]],
        },
        text={0: [" one"], 1: [" two  three"], 2: [" four"]},
    )

    transcript = _transcribe(audio, server, language=None)

    # The first chunk's timed answer names the language; its json request and
    # every later request are sent in it.
    assert server.requests == [
        (0, None, "verbose_json", 0.0),
        (0, "en", "json", 0.0),
        (1, "en", "verbose_json", 0.0),
        (1, "en", "json", 0.0),
        (2, "en", "verbose_json", 0.0),
        (2, "en", "json", 0.0),
    ]
    assert transcript == {
        "full_text": "one two three four",
        "language": "en",
        "duration": 75.0,
        "segments": [
            {"start": 0.5, "end": 1.5, "text": "one"},
            {"start": 29.5 + 0.5, "end": 29.5 + 1.5, "text": "two three"},
            {"start": 58.7 + 0.5, "end": 58.7 + 1.5, "text": "four"},
        ],
        "voice_chunks": [
            {"chunk_index": 0, "start_s": 0.0, "end_s": 29.5, "heard": "speech"},
            {"chunk_index": 1, "start_s": 29.5, "end_s": 58.7, "heard": "speech"},
            {"chunk_index": 2, "start_s": 58.7, "end_s": 75.0, "heard": "speech"},
        ],
        "dropped_chunks": [],
    }


def test_a_named_language_is_sent_with_every_request_and_joins_without_spaces():
    audio = _noise(45.0)
    server = _Server(
        timed={0: [[(0.0, 1.0, "こんにちは")]], 1: [[(0.0, 1.0, "世界")]]},
        text={0: ["こんにちは"], 1: ["世界"]},
        language="ja",
    )

    transcript = _transcribe(audio, server, language="ja")

    assert [(index, language) for index, language, _, _ in server.requests] == [
        (0, "ja"),
        (0, "ja"),
        (1, "ja"),
        (1, "ja"),
    ]
    assert transcript["full_text"] == "こんにちは世界"


def test_json_words_after_the_last_timed_segment_take_the_rest_of_the_chunk():
    assert align_text(" a b c d e", _segments((0.0, 9.56, " a b c")), 29.1) == (
        "a b c d e",
        _segments((0.0, 9.56, "a b c"), (9.56, 29.1, "d e")),
    )


def test_json_words_before_and_between_timed_segments_take_the_untimed_gaps():
    assert align_text("a b c d", _segments((2.0, 4.0, "b"), (6.0, 8.0, "d")), 10.0) == (
        "a b c d",
        _segments((0.0, 2.0, "a"), (2.0, 4.0, "b"), (4.0, 6.0, "c"), (6.0, 8.0, "d")),
    )


def test_json_words_the_timed_answer_lacks_in_timed_time_join_the_segment_before():
    assert align_text(
        "one two extra three", _segments((0.0, 5.0, "one two three")), 5.0
    ) == ("one two extra three", _segments((0.0, 5.0, "one two extra three")))
    assert align_text(
        "hypothermia. DR. DR. SOUDOS: Dress in layers.",
        _segments((7.0, 13.0, " hypothermia."), (13.0, 19.0, " Dress in layers.")),
        29.5,
    ) == (
        "hypothermia. DR. DR. SOUDOS: Dress in layers.",
        _segments(
            (7.0, 13.0, "hypothermia. DR. DR. SOUDOS:"),
            (13.0, 19.0, "Dress in layers."),
        ),
    )
    # At the start, with the first segment starting at 0, they join it.
    assert align_text(" When a big", _segments((0.0, 5.0, " a big")), 10.0) == (
        "When a big",
        _segments((0.0, 5.0, "When a big")),
    )
    # A gap shorter than one timestamp step is no untimed time.
    assert align_text("a b", _segments((0.0, 29.099999999999998, "a")), 29.1) == (
        "a b",
        _segments((0.0, 29.099999999999998, "a b")),
    )


def test_timed_words_the_json_answer_lacks_are_kept_where_they_were_timed():
    assert align_text(
        "one two", _segments((0.0, 5.0, "one two"), (5.0, 10.0, "three four.")), 10.0
    ) == (
        "one two three four.",
        _segments((0.0, 5.0, "one two"), (5.0, 10.0, "three four.")),
    )
    assert align_text("", _segments((0.0, 1.0, " hi")), 2.0) == (
        "hi",
        _segments((0.0, 1.0, "hi")),
    )


def test_where_the_answers_differ_the_json_words_take_the_timed_words_place():
    assert align_text(
        "Dr. Soto says take breaks.",
        _segments((0.0, 4.0, "Dr. Souto says"), (4.0, 8.0, "take breaks.")),
        8.0,
    ) == (
        "Dr. Soto says take breaks.",
        _segments((0.0, 4.0, "Dr. Soto says"), (4.0, 8.0, "take breaks.")),
    )
    # A longer json rendering spreads over the timed words' segments in order.
    assert align_text(
        "w1 w2 w3 w4", _segments((0.0, 1.0, "a"), (1.0, 2.0, "b")), 2.0
    ) == ("w1 w2 w3 w4", _segments((0.0, 1.0, "w1 w2"), (1.0, 2.0, "w3 w4")))
    # A shorter one, like a json decode that collapses, leaves the timed
    # words in place.
    assert align_text(
        "Dress in DR. S.:.....",
        _segments((0.0, 2.0, "Dress in layers."), (2.0, 5.0, "And as you start")),
        5.0,
    ) == (
        "Dress in layers. And as you start",
        _segments((0.0, 2.0, "Dress in layers."), (2.0, 5.0, "And as you start")),
    )


def test_a_no_space_language_aligns_by_character():
    assert align_text(
        "こんにちは世界", _segments((0.0, 1.0, "こんにちは")), 3.0, no_space=True
    ) == ("こんにちは世界", _segments((0.0, 1.0, "こんにちは"), (1.0, 3.0, "世界")))


def test_without_timed_segments_the_json_text_spans_the_chunk():
    assert align_text(" hello  world ", [], 7.5) == (
        "hello world",
        _segments((0.0, 7.5, "hello world")),
    )
    assert align_text("  ", [], 7.5) == ("", [])


def test_an_empty_timed_answer_is_asked_again_at_the_next_temperature(caplog):
    audio = _noise(10.0)
    server = _Server(
        timed={0: [[], [(0.0, 2.0, " hello")]]}, text={0: [" hello there"]}
    )

    with caplog.at_level(logging.WARNING, logger=LOGGER.name):
        transcript = _transcribe(audio, server)

    assert server.requests == [
        (0, "en", "verbose_json", 0.0),
        (0, "en", "json", 0.0),
        (0, "en", "verbose_json", 0.2),
    ]
    assert transcript["full_text"] == "hello there"
    assert transcript["segments"] == _segments(
        (0.0, 2.0, "hello"), (2.0, 10.0, "there")
    )
    assert [record.getMessage() for record in caplog.records] == [
        f"clip.wav: chunk 0 (0.00-10.00s, loudest frame "
        f"{loudest_frame_dbfs(audio):.1f} dBFS) came back with an empty "
        f"verbose_json transcript on attempt 1 of {TRANSCRIBE_ATTEMPTS} at "
        "temperature 0.0"
    ]


def test_a_chunk_never_timed_keeps_its_json_text_as_one_segment():
    """Some audio never decodes with timestamps; its json text spans the chunk."""
    audio = _noise(10.0)
    server = _Server(timed={0: [[]] * 6}, text={0: [" *BANG* *BANG*"]})

    transcript = _transcribe(audio, server)

    assert server.requests == [
        (0, "en", "verbose_json", 0.0),
        (0, "en", "json", 0.0),
    ] + [(0, "en", "verbose_json", t) for t in (0.2, 0.4, 0.6, 0.8, 1.0)]
    assert transcript["full_text"] == "*BANG* *BANG*"
    assert transcript["segments"] == _segments((0.0, 10.0, "*BANG* *BANG*"))


def test_a_looping_json_answer_is_asked_again_at_the_next_temperature(caplog):
    """The loop at 0.0 is not what the audio says: no answer at a
    loop-breaking temperature repeats it. The answer at 0.2 is kept once the
    one at 0.8 corroborates it."""
    audio = _noise(10.0)
    said = " Go! Stop cooking in your safe!"
    server = _Server(
        timed={0: [[(0.0, 4.0, said)]]},
        text={0: [LOOP, *[said] * 5]},
    )

    with caplog.at_level(logging.WARNING, logger=LOGGER.name):
        transcript = _transcribe(audio, server)

    assert server.requests == [(0, "en", "verbose_json", 0.0)] + [
        (0, "en", "json", t) for t in FALLBACK_TEMPERATURES
    ]
    assert transcript["full_text"] == "Go! Stop cooking in your safe!"
    assert transcript["segments"] == _segments(
        (0.0, 4.0, "Go! Stop cooking in your safe!")
    )
    assert [record.getMessage() for record in caplog.records] == [
        "clip.wav: chunk 0 (0.00-10.00s) came back as a repetition loop in json "
        f"(compression ratio {compression_ratio(LOOP):.2f} > 2.4) on attempt 1 of "
        f"{TRANSCRIBE_ATTEMPTS} at temperature 0.0",
        "clip.wav: chunk 0 (0.00-10.00s) looped at temperature 0.0 and no answer "
        "repeats it: kept the answer at temperature 0.2, which an answer at a "
        "loop-breaking temperature agrees with",
    ]


def test_a_json_answer_looping_on_every_attempt_raises_naming_the_chunk():
    audio = _noise(10.0)
    server = _Server(
        timed={0: [[(0.0, 4.0, " Go! Stop cooking in your safe!")]]},
        text={0: list(LOOPS)},
    )

    with pytest.raises(GarbledTranscriptError) as caught:
        _transcribe(audio, server)

    ratios = tuple(compression_ratio(loop) for loop in LOOPS)
    error = caught.value
    assert (
        error.source,
        error.chunk_index,
        error.start_s,
        error.end_s,
        error.compression_ratios,
        error.attempts,
    ) == ("clip.wav", 0, 0.0, 10.0, ratios, 6)
    assert str(error) == (
        "clip.wav: chunk 0 (0.00-10.00s) came back unusable on all 6 attempts: "
        f"6 repetition loops (compression ratio "
        f"{', '.join(f'{ratio:.2f}' for ratio in ratios)}, above 2.4) and 0 empty"
    )
    assert server.requests == [(0, "en", "verbose_json", 0.0)] + [
        (0, "en", "json", t) for t in FALLBACK_TEMPERATURES
    ]


# The cluster server's json answers, one per fallback temperature, for the
# first chunk of a ten-second clip played back to back (three plays a chunk):
# every one compresses like a loop, and every one is what the audio says.
_AND_BEAR = (
    " I'm about to light a fire and bear a grill style. Hit, or at least try."
    " Don't tell me I got it on the first try."
)
_HIT = (
    " I'm about to light a fire in Bear Grylls style Hit or at least try"
    " Don't tell me I got it on the first try"
)
_OR = (
    " I'm about to light a fire in Bear Grylls style Or at least try"
    " Don't tell me I got it on the first try"
)
REPEATED_SPEECH = (
    _AND_BEAR * 3,
    _HIT * 3,
    _HIT * 3,
    _OR * 3,
    _OR * 3,
    " I'm about to light a fire in Bear Grylls style Or at least try Don't tell"
    " me I got it on the first time I'm about the light a fire in Bear Grylls"
    " style Hit or at least try Don't tell me I got it on the first time I'm"
    " about the light a fire in Bear Grylls style Hit or at least try Don't tell"
    " me I got it on the first time",
)
# How that server answered the same chunk once at temperature 0.8: a loop that
# formed under sampling, sharing next to nothing with the temperature-0 answer.
FORMED_LOOP = (
    " I'm about about to' douIy in by**I* O* b**\" About to :I*Ie at the ; * Well"
    " I :P of.et the w* bo of. I.ast. I'll. I got about to! How '. We Are. a.e."
    " i. I'll let. I. Star. Hit. Or, at. Try Get. How? The. At. I. Out. How?"
    " About How? About How." + " About" * 300
)


def test_the_recorded_repeated_speech_compresses_like_a_loop():
    assert [round(compression_ratio(answer), 2) for answer in REPEATED_SPEECH] == [
        3.36,
        3.34,
        3.34,
        3.25,
        3.25,
        3.01,
    ]
    assert [
        round(word_agreement(REPEATED_SPEECH[0], answer), 2)
        for answer in (*REPEATED_SPEECH, FORMED_LOOP)
    ] == [1.0, 0.9, 0.9, 0.88, 0.88, 0.58, 0.05]
    assert compression_ratio(FORMED_LOOP) > GARBLED_COMPRESSION_RATIO


def test_speech_repeating_at_every_temperature_keeps_its_temperature_0_answer(
    caplog,
):
    """Every json answer of the chunk repeats, in the same words up to the
    highest temperature: the audio repeats, and the temperature-0 answer is
    its transcript."""
    audio = _noise(29.4)
    server = _Server(timed={0: [[]] * 6}, text={0: list(REPEATED_SPEECH)})

    with caplog.at_level(logging.WARNING, logger=LOGGER.name):
        transcript = _transcribe(audio, server)

    # Kept as soon as the answer at 0.8 agrees: json is not asked at 1.0.
    assert server.requests == [
        (0, "en", fmt, t)
        for t in FALLBACK_TEMPERATURES[:-1]
        for fmt in ("verbose_json", "json")
    ] + [(0, "en", "verbose_json", 1.0)]
    assert transcript["full_text"] == REPEATED_SPEECH[0].strip()
    assert transcript["segments"] == _segments((0.0, 29.4, REPEATED_SPEECH[0].strip()))
    loudest = split_for_whisper(audio)[0].loudest_frame_dbfs
    assert [record.getMessage() for record in caplog.records][-2:] == [
        "clip.wav: chunk 0 (0.00-29.40s) looped at temperature 0.0 and its "
        "answer at temperature 0.8 agrees with it (0.88): kept as repeated speech",
        f"clip.wav: chunk 0 (0.00-29.40s, loudest frame {loudest:.1f} dBFS) came "
        "back with an empty verbose_json transcript on attempt 6 of 6 at "
        "temperature 1.0",
    ]


def test_a_loop_formed_at_both_loop_breaking_temperatures_leaves_the_majority(
    caplog,
):
    """The answers at 0.8 and 1.0 are loops of their own and corroborate
    nothing; the four answers below them repeat the same speech, so the
    temperature-0 one, which three others agree with, is kept."""
    audio = _noise(29.4)
    answers = [*REPEATED_SPEECH[:4], FORMED_LOOP, FORMED_LOOP]
    server = _Server(timed={0: [[]] * 6}, text={0: list(answers)})

    with caplog.at_level(logging.WARNING, logger=LOGGER.name):
        transcript = _transcribe(audio, server)

    assert transcript["full_text"] == REPEATED_SPEECH[0].strip()
    assert server.requests == [
        (0, "en", fmt, t)
        for t in FALLBACK_TEMPERATURES
        for fmt in ("verbose_json", "json")
    ]
    assert [
        record.getMessage()
        for record in caplog.records
        if "agree with" in record.getMessage()
    ] == [
        "clip.wav: chunk 0 (0.00-29.40s) looped at temperature 0.0 and no answer "
        "at a loop-breaking temperature corroborates another: kept the answer at "
        "temperature 0.0, which 3 of the other answers agree with"
    ]
    assert whisper_transcription.MAJORITY_SUPPORT == 2


def test_three_answers_agreeing_keep_the_chunk_when_the_other_three_broke(caplog):
    """As the cluster's server answered one chunk live: repeated speech at 0.0,
    0.2 and 0.4; from 0.6 up, a stutter, a loop formed under sampling and an
    answer sharing none of their words. Half the answers agree, so the
    temperature-0 one is kept rather than failing the chunk."""
    audio = _noise(29.4)
    stutter = " I'm about about to light a lot to light to light to light."
    answers = [
        *REPEATED_SPEECH[:3],
        stutter,
        FORMED_LOOP,
        " about that's about they in by about the far",
    ]
    server = _Server(timed={0: [[]] * 6}, text={0: list(answers)})

    with caplog.at_level(logging.WARNING, logger=LOGGER.name):
        transcript = _transcribe(audio, server)

    assert transcript["full_text"] == REPEATED_SPEECH[0].strip()
    assert [
        record.getMessage()
        for record in caplog.records
        if "agree with" in record.getMessage()
    ] == [
        "clip.wav: chunk 0 (0.00-29.40s) looped at temperature 0.0 and no answer "
        "at a loop-breaking temperature corroborates another: kept the answer at "
        "temperature 0.0, which 2 of the other answers agree with"
    ]
    assert [round(word_agreement(answers[0], other), 2) for other in answers[3:]] == [
        0.2,
        0.05,
        0.05,
    ]


def test_answers_with_no_majority_and_no_corroboration_raise_as_garbled():
    """Six answers that say six different things: no faithful one exists."""
    audio = _noise(29.4)
    answers = [
        LOOP,
        " The ferry leaves at nine.",
        " Bring the red folder tomorrow.",
        LOOPS[1],
        " Nobody answered the phone.",
        " Paint dries slowly in winter.",
    ]
    server = _Server(timed={0: [[]] * 6}, text={0: list(answers)})

    with pytest.raises(GarbledTranscriptError) as caught:
        _transcribe(audio, server)

    assert caught.value.compression_ratios == (
        compression_ratio(LOOP),
        compression_ratio(LOOPS[1]),
    )
    assert str(caught.value).endswith(
        f"2 repetition loops (compression ratio {compression_ratio(LOOP):.2f}, "
        f"{compression_ratio(LOOPS[1]):.2f}, above 2.4) and 4 empty"
    )


def test_a_sound_annotation_is_kept_when_no_answer_is_speech():
    """A loop of sound annotations at 0.0 and annotations after it: no answer
    carries speech, so the lowest-temperature usable one is the transcript."""
    audio = _noise(29.4)
    answers = [
        " *Squeak*" * 40,
        " *Ding*",
        " *Demonic music*",
        " [Music]",
        " *Balloon sound*",
        " (laughs)",
    ]
    server = _Server(timed={0: [[]] * 6}, text={0: list(answers)})

    transcript = _transcribe(audio, server)

    assert transcript["full_text"] == "*Ding*"
    assert [speech_words(answer) for answer in answers] == [[]] * 6
    assert speech_words(" *Ding* Sorry! [Music] what (laughs) ♪") == ["sorry", "what"]


def test_one_high_temperature_answer_agreeing_is_enough():
    """A loop formed at 0.8, and the answer at 1.0 still says what the one at
    0.0 says."""
    audio = _noise(29.4)
    answers = [*REPEATED_SPEECH[:4], FORMED_LOOP, REPEATED_SPEECH[5]]
    server = _Server(timed={0: [[]] * 6}, text={0: list(answers)})

    transcript = _transcribe(audio, server)

    assert transcript["full_text"] == REPEATED_SPEECH[0].strip()


def _looped(**by_temperature: str) -> dict:
    return {
        float(temperature.lstrip("t").replace("_", ".")): ChunkTranscript(
            text=text, language="en", segments=[]
        )
        for temperature, text in by_temperature.items()
    }


def test_repeated_speech_needs_an_agreeing_loop_at_a_loop_breaking_temperature():
    first, hit, last = REPEATED_SPEECH[0], REPEATED_SPEECH[1], REPEATED_SPEECH[5]

    kept, temperature, agreement = repeated_speech(_looped(t0_0=first, t1_0=last))
    assert (kept.text, temperature, round(agreement, 2)) == (first, 1.0, 0.58)
    # The best agreeing answer at 0.8 or above is the one named.
    kept, temperature, agreement = repeated_speech(
        _looped(t0_0=first, t0_8=REPEATED_SPEECH[4], t1_0=last)
    )
    assert (kept.text, temperature, round(agreement, 2)) == (first, 0.8, 0.88)
    # Loops that agree only below 0.8 are how a decode loop behaves.
    assert repeated_speech(_looped(t0_0=first, t0_2=hit, t0_4=hit, t0_6=hit)) is None
    # No temperature-0 loop to keep.
    assert repeated_speech(_looped(t0_8=first, t1_0=first)) is None
    assert repeated_speech({}) is None
    assert repeated_speech(_looped(t0_0=first, t0_8=FORMED_LOOP)) is None


def test_word_agreement_is_the_share_of_words_two_answers_have_in_order():
    assert word_agreement("a b c d", "A, b. c! d?") == 1.0
    assert word_agreement("a b c d", "a b x y") == 0.5
    assert word_agreement("a b c d", "a x y z") == 0.25
    assert word_agreement("a b c d", "w x y z") == 0.0
    assert word_agreement("", "a b") == 0.0
    assert word_agreement("...", "a b") == 0.0


def test_agreement_at_the_threshold_is_repeated_speech_and_below_it_is_not():
    loop = " a b c d" * 40
    assert whisper_transcription.REPEATED_SPEECH_AGREEMENT == 0.5
    at = repeated_speech(_looped(t0_0=loop, t0_8=" a b x y" * 40))
    assert (at[1], at[2]) == (0.8, 0.5)
    assert repeated_speech(_looped(t0_0=loop, t0_8=" a x y z" * 40)) is None


def test_loops_and_empty_answers_together_raise_as_garbled():
    audio = _noise(10.0)
    server = _Server(timed={0: [[]] * 6}, text={0: [LOOP, "", LOOP, "", "", ""]})

    with pytest.raises(GarbledTranscriptError) as caught:
        _transcribe(audio, server)

    ratio = compression_ratio(LOOP)
    assert caught.value.compression_ratios == (ratio, ratio)
    assert str(caught.value).endswith(
        f"2 repetition loops (compression ratio {ratio:.2f}, {ratio:.2f}, above "
        "2.4) and 4 empty"
    )


def test_a_timed_answer_looping_on_every_attempt_leaves_the_json_text_untimed():
    audio = _noise(10.0)
    server = _Server(timed={0: [[(0.0, 1.0, LOOP)]] * 6}, text={0: [" real words"]})

    transcript = _transcribe(audio, server)

    assert server.requests == [
        (0, "en", "verbose_json", 0.0),
        (0, "en", "json", 0.0),
    ] + [(0, "en", "verbose_json", t) for t in (0.2, 0.4, 0.6, 0.8, 1.0)]
    assert transcript["segments"] == _segments((0.0, 10.0, "real words"))


def test_an_empty_answer_for_sound_on_every_attempt_raises_naming_the_chunk():
    audio = _noise(45.0)
    server = _Server(
        timed={0: [[(0.5, 1.5, " first")]], 1: [[]] * 6},
        text={0: [" first"], 1: [""] * 6},
    )

    with pytest.raises(EmptyTranscriptError) as caught:
        _transcribe(audio, server)

    chunk = split_for_whisper(audio)[1]
    error = caught.value
    assert (
        error.source,
        error.chunk_index,
        error.start_s,
        error.end_s,
        error.loudest_frame_dbfs,
        error.attempts,
    ) == ("clip.wav", 1, chunk.start_s, 45.0, chunk.loudest_frame_dbfs, 6)
    assert str(error) == (
        f"clip.wav: chunk 1 ({chunk.start_s:.2f}-45.00s, loudest frame "
        f"{chunk.loudest_frame_dbfs:.1f} dBFS) carries sound but came back with "
        "an empty transcript on all 6 attempts"
    )
    assert server.requests == [
        (0, "en", "verbose_json", 0.0),
        (0, "en", "json", 0.0),
    ] + [
        (1, "en", fmt, t)
        for t in FALLBACK_TEMPERATURES
        for fmt in ("verbose_json", "json")
    ]


def test_a_silent_chunk_may_come_back_empty_without_asking_again():
    # The cut lands at 29.0 s, the first of the zero windows, so the second
    # chunk is all silence.
    audio = np.concatenate([_noise(29.0), np.zeros(16 * RATE, dtype=np.int16)])
    server = _Server(
        timed={0: [[(0.5, 1.5, " spoken")]], 1: [[]]}, text={0: [" spoken"], 1: [""]}
    )

    transcript = _transcribe(audio, server)

    assert server.requests == [
        (0, "en", "verbose_json", 0.0),
        (0, "en", "json", 0.0),
        (1, "en", "verbose_json", 0.0),
        (1, "en", "json", 0.0),
    ]
    assert transcript["full_text"] == "spoken"
    assert transcript["segments"] == _segments((0.5, 1.5, "spoken"))


def test_a_silent_chunk_keeps_its_first_answers_without_asking_again():
    audio = np.zeros(5 * RATE, dtype=np.int16)
    server = _Server(timed={0: [[]]}, text={0: [" Thank you."]})

    transcript = _transcribe(audio, server)

    assert server.requests == [
        (0, "en", "verbose_json", 0.0),
        (0, "en", "json", 0.0),
    ]
    assert transcript["segments"] == _segments((0.0, 5.0, "Thank you."))


def test_a_failed_request_propagates_without_another_attempt():
    calls: list[tuple[int, bool, float]] = []

    def refuse(
        chunk: AudioChunk, language: str | None, timestamps: bool, temperature: float
    ) -> ChunkTranscript:
        calls.append((chunk.index, timestamps, temperature))
        raise ConnectionError("asr unreachable")

    with pytest.raises(ConnectionError) as caught:
        _transcribe(_noise(5.0), refuse)
    assert str(caught.value) == "asr unreachable"
    assert calls == [(0, True, 0.0)]


def test_retries_follow_whispers_temperature_fallback_with_a_fixed_seed():
    assert (
        FALLBACK_TEMPERATURES,
        TRANSCRIBE_ATTEMPTS,
        SAMPLING_SEED,
        GARBLED_COMPRESSION_RATIO,
    ) == ((0.0, 0.2, 0.4, 0.6, 0.8, 1.0), 6, 0, 2.4)
    assert [sampling_fields(t) for t in (0.0, 0.4)] == [
        {"temperature": "0.0", "seed": "0"},
        {"temperature": "0.4", "seed": "0"},
    ]


def _recording() -> dict:
    return json.loads(RECORDED.read_text())


RECORD_KEYS = {
    "server",
    "clip",
    "chunk",
    "chunk_start_s",
    "chunk_len_s",
    "response_format",
    "language",
    "temperature",
    "seed",
    "body",
}


def _check_recording(recording: dict) -> None:
    assert recording["servers"] == {
        "live": {
            "image": "vllm/vllm-openai-rocm:v0.23.0",
            "model": "openai/whisper-large-v3-turbo",
            "recorded": "2026-10-03",
        },
        "cpu": {
            "image": "vllm/vllm-openai-cpu:v0.23.0",
            "model": "openai/whisper-tiny",
            "recorded": "2026-10-03",
        },
        "live-nightly": {
            "image": f"vllm/vllm-openai-rocm:{VLLM_IMAGE_TAG}",
            "model": "openai/whisper-large-v3-turbo",
            "recorded": "2026-10-21",
        },
        "cpu-nightly": {
            "image": f"vllm/vllm-openai-cpu:{VLLM_IMAGE_TAG}",
            "model": "openai/whisper-tiny",
            "recorded": "2026-10-21",
        },
    }
    answers = recording["answers"]
    assert len(answers) == 35
    body_keys = {
        response_format(True): {"duration", "language", "segments", "text", "words"},
        response_format(False): {"text", "usage"},
    }
    segment_keys = {
        "avg_logprob",
        "compression_ratio",
        "end",
        "id",
        "no_speech_prob",
        "seek",
        "start",
        "temperature",
        "text",
        "tokens",
    }
    for name, answer in answers.items():
        assert set(answer) == RECORD_KEYS, name
        assert name.split("/")[:3] == [
            answer["server"],
            answer["clip"].removeprefix("v_-").split(".")[0],
            str(answer["chunk"]),
        ], name
        assert answer["response_format"] == name.split("/")[3], name
        assert set(answer["body"]) == body_keys[answer["response_format"]], name
        for segment in answer["body"].get("segments") or []:
            assert set(segment) == segment_keys, name
        assert 0 < answer["chunk_len_s"] <= whisper_transcription.CHUNK_SECONDS


def test_the_recorded_answers_keep_their_shape():
    _check_recording(_recording())


@pytest.mark.parametrize(
    "mutate",
    [
        lambda r: r["answers"].pop("cpu/pkfcMUIEMo/2/json"),
        lambda r: r["answers"]["live/IMXSEIabMM/2/json"]["body"].pop("usage"),
        lambda r: r["answers"]["live/IMXSEIabMM/3/verbose_json"]["body"]["segments"][
            0
        ].pop("tokens"),
        lambda r: r["answers"]["live/IMXSEIabMM/0/verbose_json"].update(
            response_format="json"
        ),
        lambda r: r["answers"]["cpu/IMXSEIabMM/1/json"].update(chunk_len_s=30.5),
        lambda r: r["servers"]["cpu"].update(image="vllm/vllm-openai-cpu:v0.24.0"),
    ],
)
def test_the_recording_pins_go_red_when_the_recording_drifts(mutate):
    recording = _recording()
    mutate(recording)
    with pytest.raises(AssertionError):
        _check_recording(recording)


def test_the_compression_ratio_is_the_one_the_server_reports():
    answers = _recording()["answers"]
    segments = [
        segment
        for answer in answers.values()
        for segment in answer["body"].get("segments") or []
    ]
    assert len(segments) == 46
    assert [compression_ratio(s["text"]) for s in segments] == [
        s["compression_ratio"] for s in segments
    ]
    assert compression_ratio("") == 0.0


def test_only_the_recorded_loops_are_garbled():
    answers = _recording()["answers"]
    nightly_loops = {
        f"live-nightly/IMXSEIabMM/3/json/t{t}" for t in (0.0, 0.2, 0.4, 0.6)
    }
    assert {
        name: compression_ratio(answer["body"]["text"]) > GARBLED_COMPRESSION_RATIO
        for name, answer in answers.items()
    } == {name: "/loop_" in name or name in nightly_loops for name in answers}


def _answer_kind(answer: dict) -> tuple[str, int]:
    body = answer["body"]
    text = body["text"]
    segments = body.get("segments")
    if not text.strip():
        kind = "empty"
    elif compression_ratio(text) > GARBLED_COMPRESSION_RATIO:
        kind = "loop"
    elif (
        segments is not None
        and max(s["end"] for s in segments) > (answer["chunk_len_s"])
    ):
        kind = "past_end"
    elif segments is not None and not reaches_chunk_end(
        segments, answer["chunk_len_s"]
    ):
        kind = "short_of_end"
    else:
        kind = "clean"
    return kind, len(text)


def test_the_nightly_servers_answer_each_recorded_v0_23_request():
    # The nightly ROCm server no longer cuts json answers short or answers
    # empty, and loops one temperature longer; whisper-tiny on the nightly CPU
    # server still drops a timed answer's tail.
    answers = _recording()["answers"]
    nightly = {
        (a["server"], a["clip"], a["chunk"], a["response_format"], a["temperature"]): a
        for a in answers.values()
        if a["server"].endswith("-nightly")
    }
    assert {
        name: (
            _answer_kind(answer),
            _answer_kind(
                nightly[
                    (
                        f"{answer['server']}-nightly",
                        answer["clip"],
                        answer["chunk"],
                        answer["response_format"],
                        answer["temperature"],
                    )
                ]
            ),
        )
        for name, answer in answers.items()
        if not answer["server"].endswith("-nightly")
    } == {
        "live/IMXSEIabMM/0/verbose_json": (("clean", 461), ("clean", 461)),
        "live/IMXSEIabMM/0/json/token_limit": (("clean", 5), ("clean", 456)),
        "live/IMXSEIabMM/1/verbose_json": (("clean", 465), ("clean", 465)),
        "live/IMXSEIabMM/1/json/stopped_early": (("clean", 154), ("clean", 479)),
        "live/IMXSEIabMM/2/verbose_json/empty": (("empty", 0), ("clean", 539)),
        "live/IMXSEIabMM/2/verbose_json": (("clean", 539), ("clean", 539)),
        "live/IMXSEIabMM/2/json": (("clean", 528), ("clean", 533)),
        "live/IMXSEIabMM/3/verbose_json": (("clean", 519), ("clean", 519)),
        "live/IMXSEIabMM/3/json/loop_t0.0": (("loop", 996), ("loop", 996)),
        "live/IMXSEIabMM/3/json/loop_t0.2": (("loop", 996), ("loop", 996)),
        "live/IMXSEIabMM/3/json/loop_t0.4": (("loop", 884), ("loop", 998)),
        "live/IMXSEIabMM/3/json/t0.6": (("clean", 561), ("loop", 998)),
        "cpu/pkfcMUIEMo/2/verbose_json/tail_dropped": (
            ("short_of_end", 98),
            ("short_of_end", 97),
        ),
        "cpu/pkfcMUIEMo/2/json": (("clean", 369), ("clean", 370)),
        "cpu/IMXSEIabMM/1/verbose_json/stopped_at_18s": (
            ("short_of_end", 266),
            ("short_of_end", 267),
        ),
        "cpu/IMXSEIabMM/1/json": (("clean", 464), ("clean", 464)),
        "live/vnSFKJNB94/3/verbose_json/past_duration": (
            ("past_end", 11),
            ("past_end", 11),
        ),
        "live/big_buck_bunny_clip/2/verbose_json/past_duration": (
            ("past_end", 11),
            ("past_end", 11),
        ),
    }


class _Replay:
    """Answers one chunk's requests with recorded server bodies, read by the
    processor's and the loader's parser."""

    def __init__(self, verbose_json: list[str], json_: list[str]) -> None:
        answers = _recording()["answers"]
        self.scripts = {
            "verbose_json": [answers[name]["body"] for name in verbose_json],
            "json": [answers[name]["body"] for name in json_],
        }
        self.requests: list[tuple[str, float]] = []

    def __call__(self, chunk, language, timestamps, temperature=0.0):
        fmt = response_format(timestamps)
        self.requests.append((fmt, temperature))
        return lenient_chunk_answer(self.scripts[fmt].pop(0), chunk)


def _replay(name: str, replay: _Replay) -> dict:
    seconds = _recording()["answers"][name]["chunk_len_s"]
    transcript = _transcribe(_noise(seconds), replay)
    assert transcript["duration"] == seconds
    return transcript


def test_text_the_cpu_server_dropped_after_the_last_timestamp_is_kept():
    # whisper-tiny decoded 442 text tokens with two timestamps; the server kept
    # the 26 before them and dropped the rest.
    replay = _Replay(
        ["cpu/pkfcMUIEMo/2/verbose_json/tail_dropped"], ["cpu/pkfcMUIEMo/2/json"]
    )

    transcript = _replay("cpu/pkfcMUIEMo/2/json", replay)

    assert replay.requests == [("verbose_json", 0.0), ("json", 0.0)]
    assert transcript["segments"] == _segments(
        (
            0.0,
            9.56,
            "You're not twist, turn your body and throw the snow. If it's very "
            "heavy, do not even throw the snow.",
        ),
        (
            9.56,
            29.1,
            "Turn, walk, and dump the snow. Believe me, after a snow storm, I see "
            "plenty of people coming in here because they've shuffled them "
            "properly. Especially when you get tired, the tired of you are, and "
            "more likely you are to be sloppy and making mistakes. Then the knees,",
        ),
    )


def test_text_after_a_decode_that_stopped_early_is_kept():
    # whisper-tiny ended its timed decode with <|18.00|><|18.00|> and EOS.
    replay = _Replay(
        ["cpu/IMXSEIabMM/1/verbose_json/stopped_at_18s"], ["cpu/IMXSEIabMM/1/json"]
    )

    transcript = _replay("cpu/IMXSEIabMM/1/json", replay)

    assert transcript["segments"] == _segments(
        (
            0.0,
            18.0,
            "that's the most important. You know, sacrificing a limb hurting your "
            "hand and saving your head because having your head hit the ice, "
            "especially when it comes black ice and getting a subdued human toma, "
            "blood inside the brain can be devastating for a lot of people.",
        ),
        (
            18.0,
            29.0,
            "- Sprayne strains and fractures are always near the top of the list "
            "of snow shoveling related injuries. They're usually caused by slipping "
            "and twisting. Over exertion is also considered a common cause",
        ),
    )


def _aligned(timed: str, untimed: str) -> tuple[str, list[dict]]:
    answers = _recording()["answers"]
    return align_text(
        answers[untimed]["body"]["text"],
        answers[timed]["body"]["segments"],
        answers[timed]["chunk_len_s"],
    )


def test_timed_text_a_json_answer_stopped_short_of_is_kept():
    _, segments = _aligned(
        "live/IMXSEIabMM/1/verbose_json", "live/IMXSEIabMM/1/json/stopped_early"
    )

    assert segments == _segments(
        (
            0.0,
            7.0,
            "that's the most important. Sacrificing a limb, hurting your hand and "
            "saving your head because",
        ),
        (
            7.0,
            12.0,
            "having your head hit the ice, especially when it comes to black ice "
            "and getting a subdural",
        ),
        (
            12.0,
            17.0,
            "hematoma, blood inside the brain, can be devastating for a lot of people.",
        ),
        (
            17.0,
            23.0,
            "Sprains, strains and fractures are always near the top of the list of "
            "snow shoveling related injuries.",
        ),
        (
            23.0,
            29.0,
            "They're usually caused by slipping and twisting. Overexertion is also "
            "considered a common cause for",
        ),
    )


def test_a_json_answer_that_spent_its_tokens_elsewhere_keeps_the_timed_text():
    # The live json decode ran to its 444-token limit and answered " When".
    replay = _Replay(
        ["live/IMXSEIabMM/0/verbose_json"], ["live/IMXSEIabMM/0/json/token_limit"]
    )

    transcript = _replay("live/IMXSEIabMM/0/verbose_json", replay)

    timed = _recording()["answers"]["live/IMXSEIabMM/0/verbose_json"]["body"]
    assert transcript["full_text"] == " ".join(timed["text"].split())
    assert transcript["segments"] == _segments(
        (0.0, 29.8, " ".join(timed["text"].split()))
    )


def test_the_json_answer_a_live_loop_broke_into_is_timed_by_the_timed_answer():
    text, segments = _aligned(
        "live/IMXSEIabMM/3/verbose_json", "live/IMXSEIabMM/3/json/t0.6"
    )

    assert text == " ".join(segment["text"] for segment in segments)
    assert segments == _segments(
        (
            0.0,
            7.0,
            "or you lift it improperly. And lots of people end up in the ER after "
            "being hit by a shovel, usually after slipping.",
        ),
        (
            7.0,
            13.0,
            "Dr. Souto says the other thing to remember is to dress properly to "
            "prevent hypothermia. DR. DR. DR. DR. SOUDOS, DR. DR. DR. DR. SOUDOS:",
        ),
        (
            13.0,
            19.0,
            "Dress in layers. And as you start getting heated up, you take a top "
            "layer off to cool off a little bit.",
        ),
        (
            19.0,
            23.0,
            "If you're going to be out there for a long time, you start to break a "
            "sweat, then you calm down.",
        ),
        (
            23.0,
            29.5,
            "The sweat wets your clothes, the clothes stay wet. Now they get cold, "
            "and that's how you become hypothermic.",
        ),
    )


def test_a_live_empty_timed_answer_is_asked_again_and_both_answers_combine():
    # The live server decoded 213 tokens with no timestamp pair and answered
    # empty; asked again it answered with eight segments.
    replay = _Replay(
        ["live/IMXSEIabMM/2/verbose_json/empty", "live/IMXSEIabMM/2/verbose_json"],
        ["live/IMXSEIabMM/2/json"],
    )

    transcript = _replay("live/IMXSEIabMM/2/verbose_json", replay)

    assert replay.requests == [
        ("verbose_json", 0.0),
        ("json", 0.0),
        ("verbose_json", 0.2),
    ]
    assert transcript["segments"] == _segments(
        (0.0, 3.0, "for emergency room visits after snow shoveling."),
        (
            3.0,
            7.76,
            "It can cause dehydration, fatigue and in some cases, heart attack.",
        ),
        (
            7.76,
            12.06,
            "If you could do something that's light, moderate activity, doesn't "
            "get yourself huffing and",
        ),
        (12.06, 14.06, "puffing too much, that's fine."),
        (
            14.06,
            18.78,
            "But if you have a heart problem, high blood pressure, chronic back "
            "problems, those are",
        ),
        (
            18.78,
            22.92,
            "things that it would be best deferred to somebody else to do for you.",
        ),
        (
            22.92,
            27.04,
            "You're also at an increased risk for lower back injuries when you're "
            "shoveling.",
        ),
        (27.04, 29.8, "They're usually caused when you try to lift too much snow."),
    )


def _form_field(raw: bytes, name: str) -> str | None:
    found = re.search(rb'name="' + name.encode() + rb'"\r\n\r\n([^\r]*)\r\n', raw)
    return found.group(1).decode() if found else None


class _LoaderWhisper:
    """A real HTTP server for the remote loader: answers each response format
    from its own script, or ``answer(filename, format)`` when given, or HTTP
    ``status`` when it is not 200, and records each request's headers and form
    fields."""

    def __init__(
        self,
        timed: list[str] = (),
        untimed: list[str] = (),
        answer=None,
        status: int = 200,
    ) -> None:
        self.scripts = {"verbose_json": list(timed), "json": list(untimed)}
        self.answer = answer
        self.status = status
        self.requests: list[dict] = []
        self.lock = threading.Lock()
        whisper = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                raw = self.rfile.read(int(self.headers["Content-Length"]))
                fmt = _form_field(raw, "response_format")
                filename = re.search(rb'filename="([^"]+)"', raw).group(1).decode()
                with whisper.lock:
                    whisper.requests.append(
                        {
                            "authorization": self.headers.get("Authorization"),
                            "format": fmt,
                            "model": _form_field(raw, "model"),
                            "language": _form_field(raw, "language"),
                            "temperature": _form_field(raw, "temperature"),
                            "seed": _form_field(raw, "seed"),
                            "filename": filename,
                        }
                    )
                    text = (
                        whisper.answer(filename, fmt)
                        if whisper.answer
                        else whisper.scripts[fmt].pop(0)
                    )
                if whisper.status != 200:
                    self.send_response(whisper.status)
                    self.end_headers()
                    return
                answer = {"text": text}
                if fmt == "verbose_json":
                    answer.update(
                        language="en",
                        duration="1.0",
                        segments=(
                            [{"start": 0.0, "end": 1.0, "text": text}] if text else []
                        ),
                    )
                body = json.dumps(answer).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def __enter__(self):
        self.thread.start()
        return f"http://127.0.0.1:{self.server.server_port}"

    def __exit__(self, *args):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)


@pytest.fixture
def loader_detector():
    with ScriptedVoiceDetector() as running:
        yield running


def _remote_loader_wrapper(url: str, voice_url: str):
    loader = RemoteWhisperLoader(
        "openai/whisper-tiny",
        {
            "remote_inference_url": url,
            "remote_inference_api_key": "loader-key",
            "voice_detection_url": voice_url,
        },
        LOGGER,
    )
    wrapper, _ = loader.load_model()
    return wrapper


def _one_chunk(seconds: float, heard: str = "speech") -> list[dict]:
    return [{"chunk_index": 0, "start_s": 0.0, "end_s": seconds, "heard": heard}]


def _loader_request(
    fmt: str, temperature: str, language: str | None, filename: str = "tone.wav"
) -> dict:
    return {
        "authorization": "Bearer loader-key",
        "format": fmt,
        "model": "openai/whisper-tiny",
        "language": language,
        "temperature": temperature,
        "seed": "0",
        "filename": filename,
    }


def test_the_remote_loader_times_the_json_text_and_retries_an_empty_timed_answer(
    tmp_path, loader_detector
):
    clip = tmp_path / "tone.wav"
    clip.write_bytes(wav_bytes(_noise(2.0)))
    whisper = _LoaderWhisper(timed=["", " hello"], untimed=[" hello there"])

    with whisper as url:
        result = _remote_loader_wrapper(url, loader_detector.url).transcribe(str(clip))

    assert result == {
        "text": "hello there",
        "language": "en",
        "duration": 2.0,
        "segments": [
            {"start": 0.0, "end": 1.0, "text": "hello"},
            {"start": 1.0, "end": 2.0, "text": "there"},
        ],
        "voice_chunks": _one_chunk(2.0),
        "dropped_chunks": [],
    }
    # The detector is asked once, with its own endpoint's headers: the
    # transcription key stays with the transcription server.
    assert loader_detector.requests == [(_noise(2.0).tobytes(), None)]
    assert whisper.requests == [
        _loader_request("verbose_json", "0.0", None),
        _loader_request("json", "0.0", "en"),
        _loader_request("verbose_json", "0.2", "en"),
    ]


def test_the_remote_loader_raises_when_sound_keeps_coming_back_empty(
    tmp_path, loader_detector
):
    clip = tmp_path / "tone.wav"
    clip.write_bytes(wav_bytes(_noise(1.0)))
    whisper = _LoaderWhisper(
        timed=[""] * TRANSCRIBE_ATTEMPTS, untimed=[""] * TRANSCRIBE_ATTEMPTS
    )

    with whisper as url:
        with pytest.raises(EmptyTranscriptError) as caught:
            _remote_loader_wrapper(url, loader_detector.url).transcribe(
                str(clip), language="en"
            )

    assert (caught.value.source, caught.value.chunk_index, caught.value.attempts) == (
        str(clip),
        0,
        TRANSCRIBE_ATTEMPTS,
    )
    assert whisper.requests == [
        _loader_request(fmt, str(t), "en")
        for t in FALLBACK_TEMPERATURES
        for fmt in ("verbose_json", "json")
    ]


def test_concurrent_transcriptions_through_one_loader_keep_their_own_text(
    tmp_path, loader_detector
):
    names = [f"clip{index}.wav" for index in range(8)]
    for index, name in enumerate(names):
        (tmp_path / name).write_bytes(wav_bytes(_noise(2.0, seed=index)))
    ready = threading.Barrier(len(names))
    whisper = _LoaderWhisper(answer=lambda filename, fmt: f" {filename} {fmt}")

    with whisper as url:
        wrapper = _remote_loader_wrapper(url, loader_detector.url)

        def run(name: str) -> dict:
            ready.wait(timeout=10)
            return wrapper.transcribe(str(tmp_path / name), language="en")

        with ThreadPoolExecutor(max_workers=len(names)) as pool:
            results = dict(zip(names, pool.map(run, names)))

    assert results == {
        name: {
            "text": f"{name} json",
            "language": "en",
            "duration": 2.0,
            "segments": [{"start": 0.0, "end": 1.0, "text": f"{name} json"}],
            "voice_chunks": _one_chunk(2.0),
            "dropped_chunks": [],
        }
        for name in names
    }
    assert sorted(audio for audio, _ in loader_detector.requests) == sorted(
        _noise(2.0, seed=index).tobytes() for index in range(len(names))
    )
    assert sorted(
        (request["filename"], request["format"]) for request in whisper.requests
    ) == sorted((name, fmt) for name in names for fmt in ("verbose_json", "json"))


def test_a_failing_server_raises_from_the_loader_without_another_attempt(
    tmp_path, loader_detector
):
    clip = tmp_path / "tone.wav"
    clip.write_bytes(wav_bytes(_noise(1.0)))
    whisper = _LoaderWhisper(answer=lambda filename, fmt: " hello", status=503)

    with whisper as url:
        with pytest.raises(requests.HTTPError) as caught:
            _remote_loader_wrapper(url, loader_detector.url).transcribe(
                str(clip), language="en"
            )

    assert str(caught.value) == (
        f"503 Server Error: Service Unavailable for url: {url}/v1/audio/transcriptions"
    )
    assert whisper.requests == [_loader_request("verbose_json", "0.0", "en")]


def test_the_remote_loader_sends_nothing_for_a_clip_with_no_voice(tmp_path):
    clip = tmp_path / "tone.wav"
    clip.write_bytes(wav_bytes(_noise(2.0)))
    whisper = _LoaderWhisper(answer=lambda filename, fmt: " Thank you.")

    with whisper as url, ScriptedVoiceDetector(lambda samples: "none") as detector:
        result = _remote_loader_wrapper(url, detector.url).transcribe(str(clip))

    assert result == {
        "text": "",
        "language": "unknown",
        "duration": 2.0,
        "segments": [],
        "voice_chunks": _one_chunk(2.0, "none"),
        "dropped_chunks": [],
    }
    assert whisper.requests == []
    assert detector.requests == [(_noise(2.0).tobytes(), None)]


def test_the_remote_loader_raises_when_the_detector_gives_no_answer(
    tmp_path, loader_detector
):
    clip = tmp_path / "tone.wav"
    clip.write_bytes(wav_bytes(_noise(2.0)))
    whisper = _LoaderWhisper(answer=lambda filename, fmt: " hello")
    loader_detector.fail_status = 503

    with whisper as url:
        with pytest.raises(VoiceDetectionError) as caught:
            _remote_loader_wrapper(url, loader_detector.url).transcribe(str(clip))

    assert caught.value.args == (
        f"voice detection at {loader_detector.url}/detect/voice gave no answer "
        'for chunk 0 (0.00-2.00s): HTTP 503: {"detail":"detector failing"}',
    )
    assert whisper.requests == []


def test_the_remote_loader_needs_a_voice_detector():
    with pytest.raises(ValueError) as refused:
        RemoteWhisperLoader(
            "openai/whisper-tiny",
            {"remote_inference_url": "http://whisper.internal:8000"},
            LOGGER,
        )

    assert refused.value.args == (
        "voice_detection_url required for remote Whisper loader",
    )


def test_segment_times_past_the_chunk_are_clamped_to_it(caplog):
    # The live server timed "Thank you." to 29.98 s on an 18.77 s chunk.
    answer = _recording()["answers"]["live/vnSFKJNB94/3/verbose_json/past_duration"]
    duration = float(answer["body"]["duration"])
    chunk = AudioChunk(0, 0, np.zeros(round(duration * RATE), dtype=np.int16))

    with caplog.at_level(logging.DEBUG, logger=whisper_transcription.__name__):
        parsed = lenient_chunk_answer(answer["body"], chunk)

    assert parsed.segments == _segments((0.0, 18.769625, "Thank you."))
    assert [record.getMessage() for record in caplog.records] == [
        "segment time 29.98s is past the chunk's 18.77s; clamped"
    ]
    assert (clamp_to_duration(18.0, 18.5), clamp_to_duration(18.5, 18.5)) == (
        18.0,
        18.5,
    )


def test_no_segment_reaches_into_the_next_chunk():
    # The live server timed big_buck_bunny_clip chunk 2 (59.2-88.4 s) to
    # 29.98 s, 59.2-89.18 s in the clip, past the next chunk's start.
    recorded = _recording()["answers"][
        "live/big_buck_bunny_clip/2/verbose_json/past_duration"
    ]["body"]
    audio = _noise(45.0)
    audio[467200:468800] = 0
    first, second = split_for_whisper(audio)
    assert (first.end_s, second.start_s) == (29.2, 29.2)

    def server(chunk, language, timestamps, temperature=0.0):
        if not timestamps:
            return ChunkTranscript(text=" Thank you.", language=None, segments=[])
        if chunk.index == 0:
            return ChunkTranscript(
                text=recorded["text"], language="en", segments=recorded["segments"]
            )
        return ChunkTranscript(
            text=" Thank you.",
            language="en",
            segments=_segments((0.0, 2.0, " Thank you.")),
        )

    transcript = _transcribe(audio, server)

    assert transcript["segments"] == _segments(
        (0.0, 29.2, "Thank you."), (29.2, 29.2 + 2.0, "Thank you.")
    )


@pytest.mark.parametrize(
    "name",
    [
        "live/IMXSEIabMM/0/verbose_json",
        "live/IMXSEIabMM/1/verbose_json",
        "live/IMXSEIabMM/3/verbose_json",
    ],
)
def test_a_timed_answer_running_to_the_chunk_end_is_kept_without_json(name):
    # The json answers recorded for these chunks loop, stop early or spend
    # their tokens elsewhere; none is asked.
    replay = _Replay([name], [])
    answer = _recording()["answers"][name]

    transcript = _replay(name, replay)

    duration = answer["chunk_len_s"]
    assert replay.requests == [("verbose_json", 0.0)]
    assert transcript["segments"] == [
        {
            "start": segment["start"],
            "end": min(segment["end"], duration),
            "text": " ".join(segment["text"].split()),
        }
        for segment in answer["body"]["segments"]
    ]


def test_a_timed_answer_past_the_chunk_end_is_clamped_and_music_kept_empty():
    """Music the server times past the chunk's end as "Thank you.": the
    segment is clamped to the chunk, and the answer (mean log-probability
    -1.05) is not speech, as the json answer the server gave the same chunk
    (" you") carries no other speech, so the chunk keeps no text."""
    name = "live/vnSFKJNB94/3/verbose_json/past_duration"
    replay = _Replay([name], [])
    replay.scripts["json"].append({"text": " you"})
    answer = _recording()["answers"][name]
    duration = answer["chunk_len_s"]
    chunk = AudioChunk(0, 0, _noise(duration))

    parsed = lenient_chunk_answer(answer["body"], chunk)
    transcript = _replay(name, replay)

    assert parsed.segments == [{"start": 0.0, "end": duration, "text": "Thank you."}]
    assert round(parsed.avg_logprob, 2) == -1.05
    assert replay.requests == [("verbose_json", 0.0), ("json", 0.0)]
    assert (transcript["full_text"], transcript["segments"]) == ("", [])


def test_running_to_the_chunk_end_allows_less_than_one_timestamp_step():
    # 18.769625 s is no multiple of 0.02 s; the last timestamp a decode
    # covering it can give is 18.76 s.
    audio = _noise(18.769625)
    assert len(audio) == 300314
    to_end = _Server(timed={0: [[(0.0, 18.76, " all of it")]]}, text={0: []})
    short = _Server(
        timed={0: [[(0.0, 18.26, " most of it")]]}, text={0: [" most of it here"]}
    )

    assert _transcribe(audio, to_end)["full_text"] == "all of it"
    assert _transcribe(audio, short)["full_text"] == "most of it here"
    assert to_end.requests == [(0, "en", "verbose_json", 0.0)]
    assert short.requests == [(0, "en", "verbose_json", 0.0), (0, "en", "json", 0.0)]
    assert (
        reaches_chunk_end(_segments((0.0, 18.76, "a")), 18.769625),
        reaches_chunk_end(_segments((0.0, 18.749, "a")), 18.769625),
        reaches_chunk_end([], 18.769625),
    ) == (True, False, False)


def test_a_looping_timed_answer_running_to_the_end_is_asked_again():
    audio = _noise(10.0)
    server = _Server(
        timed={0: [[(0.0, 10.0, LOOP)], [(0.0, 10.0, " Stop cooking, go!")]]},
        text={0: [" Stop cooking, go!"]},
    )

    transcript = _transcribe(audio, server)

    assert server.requests == [
        (0, "en", "verbose_json", 0.0),
        (0, "en", "json", 0.0),
        (0, "en", "verbose_json", 0.2),
    ]
    assert transcript["segments"] == _segments((0.0, 10.0, "Stop cooking, go!"))


def test_a_timestamp_equal_to_the_duration_at_its_resolution_is_not_logged(caplog):
    # vLLM times a segment end as 0.02 * 1470, one rounding step past the
    # 29.4 s of a 470400-sample chunk.
    timestamp = 0.02 * 1470
    assert timestamp > 470400 / RATE

    with caplog.at_level(logging.DEBUG, logger=whisper_transcription.__name__):
        clamped = [
            clamp_to_duration(timestamp, 470400 / RATE),
            clamp_to_duration(29.41, 29.4),
        ]

    assert clamped == [29.4, 29.4]
    assert [record.getMessage() for record in caplog.records] == [
        "segment time 29.41s is past the chunk's 29.40s; clamped"
    ]


# Whole fallback ladders the cluster's server answered (both formats at every
# temperature) for chunks of the tracked clip's ten seconds played back to
# back, and for a speech clip whose answer at 0.0 is a decode loop.
LADDERS = (
    Path(__file__).parent / "fixtures" / "vllm_whisper_repeated_speech_ladders.json"
)


def _ladders() -> list[dict]:
    return json.loads(LADDERS.read_text())["ladders"]


class _LadderServer:
    """Answers each request with the recorded answer for its format and
    temperature, and records the requests."""

    def __init__(self, ladder: dict):
        self.answers = {
            (answer["response_format"], answer["temperature"]): answer["body"]
            for answer in ladder["answers"]
        }
        self.requests: list[tuple[str, float]] = []

    def __call__(self, chunk, language, timestamps, temperature=0.0):
        fmt = response_format(timestamps)
        self.requests.append((fmt, temperature))
        return lenient_chunk_answer(self.answers[(fmt, temperature)], chunk)

    def raw(self, fmt: str, temperature: float) -> str:
        return self.answers[(fmt, temperature)]["text"]

    def text(self, fmt: str, temperature: float) -> str:
        return " ".join(self.raw(fmt, temperature).split())


def test_the_recorded_ladders_keep_their_shape():
    from cogniverse_foundation.inference_specs import get_inference_service_spec

    document = json.loads(LADDERS.read_text())
    assert document["server"]["model"] == (
        get_inference_service_spec("vllm_asr").model_id
    )
    ladders = document["ladders"]
    assert [(ladder["clip"], ladder["chunk"]) for ladder in ladders] == [
        ("tracked_video_audio_x36.wav", 4),
        ("tracked_video_audio_x36.wav", 11),
        ("tracked_video_audio_x36.wav", 11),
        ("tracked_video_audio_x36.wav", 10),
        ("v_-IMXSEIabMM.mp4", 3),
        ("tracked_video_audio_x36.wav", 7),
        ("v_-vnSFKJNB94.mp4", 1),
        ("big_buck_bunny_clip.mp4", 11),
        ("big_buck_bunny_clip.mp4", 7),
        ("v_-vnSFKJNB94.mp4", 2),
    ]
    assert {
        type(segment["avg_logprob"])
        for ladder in ladders
        for answer in ladder["answers"]
        if answer["response_format"] == "verbose_json"
        for segment in answer["body"]["segments"]
    } == {float}
    for ladder in ladders:
        assert sorted(
            (answer["response_format"], answer["temperature"])
            for answer in ladder["answers"]
        ) == sorted(
            (response_format(timestamps), temperature)
            for timestamps in (True, False)
            for temperature in FALLBACK_TEMPERATURES
        )
        assert ladder["loudest_frame_dbfs"] > whisper_transcription.SILENCE_FLOOR_DBFS


def _ladder_transcribed(ladder: dict, caplog) -> tuple[_LadderServer, dict, list[str]]:
    server = _LadderServer(ladder)
    audio = _noise(ladder["chunk_len_s"])
    with caplog.at_level(logging.WARNING, logger=LOGGER.name):
        transcript = _transcribe(audio, server)
    decisions = [
        record.getMessage()
        for record in caplog.records
        if "repetition loop" not in record.getMessage()
        and "empty" not in record.getMessage()
    ]
    return server, transcript, decisions


def _asked_through(last_json: float) -> list[tuple[str, float]]:
    """Both formats up to ``last_json``, then the timed answer alone."""
    asked = [
        (fmt, t)
        for t in FALLBACK_TEMPERATURES
        if t <= last_json
        for fmt in ("verbose_json", "json")
    ]
    return asked + [("verbose_json", t) for t in FALLBACK_TEMPERATURES if t > last_json]


def test_an_answer_at_1_0_that_does_not_loop_is_compared_before_it_is_kept(caplog):
    """Every answer up to 0.8 repeats the ten seconds three times; the one at
    1.0 does not loop and says something else (0.09 of the words). The answer
    at 0.8 repeats the one at 0.0, which is kept, and the timed answer at 1.0
    that disagrees with it times nothing."""
    ladder = _ladders()[0]
    server, transcript, decisions = _ladder_transcribed(ladder, caplog)

    assert server.requests == _asked_through(0.8)
    assert transcript["full_text"] == server.text("json", 0.0)
    assert transcript["segments"] == _segments(
        (0.0, ladder["chunk_len_s"], server.text("json", 0.0))
    )
    assert decisions == [
        "clip.wav: chunk 0 (0.00-29.20s) looped at temperature 0.0 and its answer "
        "at temperature 0.8 agrees with it (0.73): kept as repeated speech",
        "clip.wav: chunk 0 (0.00-29.20s) timed answer at temperature 1.0 does not "
        "agree with the transcript (0.13): not used for timing",
    ]
    assert (
        round(word_agreement(server.text("json", 1.0), transcript["full_text"]), 2)
        == 0.09
    )


def test_a_low_temperature_answer_that_does_not_loop_waits_for_the_comparison(
    caplog,
):
    """The answer at 0.4 is three words; it does not loop, and keeping it
    would drop the chunk's speech. The answer at 0.8 repeats the one at 0.0."""
    ladder = _ladders()[1]
    server, transcript, decisions = _ladder_transcribed(ladder, caplog)

    assert compression_ratio(server.raw("json", 0.4)) < GARBLED_COMPRESSION_RATIO
    assert server.requests == _asked_through(0.8)
    assert transcript["full_text"] == server.text("json", 0.0)
    assert decisions == [
        "clip.wav: chunk 0 (0.00-29.20s) looped at temperature 0.0 and its answer "
        "at temperature 0.8 agrees with it (0.62): kept as repeated speech",
    ]


def test_a_decode_loop_at_0_0_keeps_the_answer_a_loop_breaking_one_corroborates(
    caplog,
):
    """The answer at 0.0 is a decode loop (compression 21.4) nothing repeats;
    the one at 0.2 repeats the ten seconds three times and the one at 0.8
    agrees with it."""
    ladder = _ladders()[2]
    server, transcript, decisions = _ladder_transcribed(ladder, caplog)

    assert round(compression_ratio(server.raw("json", 0.0)), 1) == 21.4
    assert server.requests == _asked_through(1.0)
    assert transcript["full_text"] == server.text("json", 0.2)
    assert decisions == [
        "clip.wav: chunk 0 (0.00-29.20s) looped at temperature 0.0 and no answer "
        "repeats it: kept the answer at temperature 0.2, which an answer at a "
        "loop-breaking temperature agrees with",
    ]


def test_a_timed_answer_that_disagrees_at_1_0_times_nothing(caplog):
    ladder = _ladders()[3]
    server, transcript, decisions = _ladder_transcribed(ladder, caplog)

    assert server.requests == _asked_through(0.8)
    assert transcript["segments"] == _segments(
        (0.0, ladder["chunk_len_s"], server.text("json", 0.0))
    )
    assert decisions == [
        "clip.wav: chunk 0 (0.00-29.60s) looped at temperature 0.0 and its answer "
        "at temperature 0.8 agrees with it (0.88): kept as repeated speech",
        "clip.wav: chunk 0 (0.00-29.60s) timed answer at temperature 1.0 does not "
        "agree with the transcript (0.45): not used for timing",
    ]


def test_a_timed_answer_at_0_0_that_runs_to_the_end_needs_no_json(caplog):
    """The json answer at 0.0 would be a decode loop; the timed one is not and
    runs to the end of the chunk, so it is the transcript."""
    ladder = _ladders()[4]
    server, transcript, decisions = _ladder_transcribed(ladder, caplog)

    assert server.requests == [("verbose_json", 0.0)]
    assert transcript["full_text"] == server.text("verbose_json", 0.0)
    assert decisions == []


def test_both_loop_breaking_answers_broken_keep_the_majority(caplog):
    """Repeated speech up to 0.6; at 0.8 a loop formed under sampling and at
    1.0 an answer sharing a fifth of its words. The temperature-0 answer, which
    the three answers below 0.8 agree with, is kept."""
    ladder = _ladders()[5]
    server, transcript, decisions = _ladder_transcribed(ladder, caplog)

    assert server.requests == _asked_through(1.0)
    assert transcript["full_text"] == server.text("json", 0.0)
    assert decisions[0] == (
        "clip.wav: chunk 0 (0.00-29.70s) looped at temperature 0.0 and no answer "
        "at a loop-breaking temperature corroborates another: kept the answer at "
        "temperature 0.0, which 3 of the other answers agree with"
    )
    assert (
        round(word_agreement(server.text("json", 1.0), server.text("json", 0.0)), 2)
        == 0.23
    )


def test_a_chunk_with_no_faithful_answer_raises_rather_than_keeping_one(caplog):
    """Every json answer disagrees with every other; the timed answer at 0.8
    has nothing to agree with. The chunk raises instead of keeping one."""
    ladder = _ladders()[6]
    server = _LadderServer(ladder)

    with (
        caplog.at_level(logging.WARNING, logger=LOGGER.name),
        pytest.raises(GarbledTranscriptError) as caught,
    ):
        _transcribe(_noise(ladder["chunk_len_s"]), server)

    assert str(caught.value) == (
        "clip.wav: chunk 0 (0.00-29.00s) came back unusable on all 6 attempts: "
        "4 repetition loops (compression ratio 3.58, 5.70, 6.28, 36.47, above 2.4) "
        "and 2 empty"
    )
    assert [
        record.getMessage()
        for record in caplog.records
        if "nothing to agree with" in record.getMessage()
    ] == [
        "clip.wav: chunk 0 (0.00-29.00s) has no faithful json answer and its timed "
        "answer at temperature 0.8 has nothing to agree with: not used"
    ]


def _without_log_probabilities(ladder: dict) -> dict:
    """``ladder`` as a server reporting no ``avg_logprob`` would answer it."""
    stripped = json.loads(json.dumps(ladder))
    for answer in stripped["answers"]:
        for segment in answer["body"].get("segments") or []:
            del segment["avg_logprob"]
    return stripped


def test_a_timed_answer_disagreeing_after_a_loop_times_nothing(caplog):
    """Music, from a server reporting no log-probabilities: the json answers
    are sound annotations; the timed answer at 0.2 is speech the json answers
    do not contain, so it supplies no words."""
    ladder = _without_log_probabilities(_ladders()[7])
    server, transcript, decisions = _ladder_transcribed(ladder, caplog)

    assert transcript["segments"] == _segments(
        (0.0, ladder["chunk_len_s"], server.text("json", 0.4))
    )
    assert decisions == [
        "clip.wav: chunk 0 (0.00-29.70s) looped at temperature 0.0 and no answer "
        "repeats it: kept the answer at temperature 0.4, which an answer at a "
        "loop-breaking temperature agrees with",
        "clip.wav: chunk 0 (0.00-29.70s) timed answer at temperature 0.2 does not "
        "agree with the transcript (0.00): not used for timing",
    ]


def test_the_recorded_timed_answers_at_0_0_fall_either_side_of_the_threshold():
    """Speech, including the chunks whose answers loop, scores well above
    the threshold; the music the server answers with a phrase below it."""
    means = [
        lenient_chunk_answer(
            next(
                answer["body"]
                for answer in ladder["answers"]
                if (answer["response_format"], answer["temperature"])
                == ("verbose_json", 0.0)
            ),
            AudioChunk(0, 0, _noise(ladder["chunk_len_s"])),
        ).avg_logprob
        for ladder in _ladders()
    ]

    assert [None if mean is None else round(mean, 2) for mean in means] == [
        -0.25,
        -0.19,
        -0.19,
        -0.17,
        -0.14,
        -0.19,
        -0.67,
        None,
        -1.21,
        None,
    ]
    assert NON_SPEECH_AVG_LOGPROB == -1.0


def test_a_chunk_whose_timed_answer_is_improbable_is_transcribed_empty(caplog):
    """Music: the timed answer at 0.0 is a phrase (mean log-probability
    -1.21) and the json answer at 0.0 a loop of sound annotations. The chunk
    is not speech; it is asked nothing more and keeps no text."""
    ladder = _ladders()[8]
    server, transcript, decisions = _ladder_transcribed(ladder, caplog)

    assert server.requests == [("verbose_json", 0.0), ("json", 0.0)]
    assert (transcript["full_text"], transcript["segments"]) == ("", [])
    assert decisions == [
        'clip.wav: chunk 0 (0.00-29.70s) timed answer " I\'m going to go." at '
        "temperature 0.0 has mean log-probability -1.21 < -1.0 and the json "
        "answer carries no other speech: not speech, kept no text"
    ]


def test_a_chunk_whose_timed_answer_at_0_0_is_empty_is_judged_at_0_2(caplog):
    """Music: the timed answer at 0.0 is empty and the json one a sound
    annotation; the timed answer at 0.2 is a phrase (-1.54) that would
    otherwise supply the chunk's words."""
    ladder = _ladders()[9]
    server, transcript, decisions = _ladder_transcribed(ladder, caplog)

    assert server.requests == [
        ("verbose_json", 0.0),
        ("json", 0.0),
        ("verbose_json", 0.2),
    ]
    assert (transcript["full_text"], transcript["segments"]) == ("", [])
    assert decisions == [
        "clip.wav: chunk 0 (0.00-29.30s) timed answer \" I'm going to go back to "
        'the next one." at temperature 0.2 has mean log-probability -1.54 < '
        "-1.0 and the json answer carries no other speech: not speech, kept no "
        "text"
    ]


def test_a_looping_music_chunk_is_judged_by_its_timed_answer_at_0_2(caplog):
    """The same music with the recorded log-probabilities: the timed answer
    at 0.0 is empty, the one at 0.2 (-1.14) is improbable and the json answer
    at 0.2 holds only sound annotations: not speech."""
    ladder = _ladders()[7]
    server, transcript, decisions = _ladder_transcribed(ladder, caplog)

    assert server.requests == [
        ("verbose_json", 0.0),
        ("json", 0.0),
        ("verbose_json", 0.2),
        ("json", 0.2),
    ]
    assert (transcript["full_text"], transcript["segments"]) == ("", [])
    assert decisions == [
        f"clip.wav: chunk 0 (0.00-29.70s) timed answer {server.raw('verbose_json', 0.2)!r} "
        "at temperature 0.2 has mean log-probability -1.14 < -1.0 and the json "
        "answer carries no other speech: not speech, kept no text"
    ]


# Elephant Dream's first chunk on the cluster's server: an improbable timed
# answer over Proog's opening lines, which the json answer carries.
ELEPHANT_TIMED = " I'm sorry."
ELEPHANT_SPEECH = (
    " At the left we can see... we can see... at the right we can see the hat"
    " snarlers. Everything is safe, perfectly safe. Emo? Emo?"
)


def _improbable_then(json_text: str):
    requests: list[tuple[str, float]] = []

    def server(chunk, language, timestamps, temperature=0.0):
        requests.append((response_format(timestamps), temperature))
        if timestamps:
            return ChunkTranscript(
                text=ELEPHANT_TIMED,
                language="en",
                segments=_segments((0.0, 2.0, ELEPHANT_TIMED)),
                avg_logprob=-1.63,
            )
        return ChunkTranscript(text=json_text, language=None, segments=[])

    return server, requests


def test_speech_in_the_json_answer_outweighs_an_improbable_timed_one(caplog):
    server, requests = _improbable_then(ELEPHANT_SPEECH)

    with caplog.at_level(logging.WARNING, logger=LOGGER.name):
        transcript = _transcribe(_noise(29.4), server)

    assert requests == [("verbose_json", 0.0), ("json", 0.0)]
    assert transcript["segments"] == _segments(
        (0.0, 29.4, " ".join(ELEPHANT_SPEECH.split()))
    )
    assert [record.getMessage() for record in caplog.records] == [
        'clip.wav: chunk 0 (0.00-29.40s) timed answer " I\'m sorry." at '
        "temperature 0.0 has mean log-probability -1.63 < -1.0 but the json "
        "answer carries other speech (0.00): transcribed from json answers alone"
    ]


def test_a_json_answer_repeating_an_improbable_timed_one_is_not_speech():
    server, requests = _improbable_then(ELEPHANT_TIMED)

    transcript = _transcribe(_noise(29.4), server)

    assert requests == [("verbose_json", 0.0), ("json", 0.0)]
    assert (transcript["full_text"], transcript["segments"]) == ("", [])


def test_a_timed_answer_above_0_2_is_not_judged():
    audio = _noise(10.0)
    server = _Server(
        timed={
            0: [
                [],
                [],
                [(0.5, 10.0, " speech the sampling made improbable")],
            ]
        },
        text={0: [" speech the sampling made improbable"] * 3},
    )

    def low_at_0_4(chunk, language, timestamps, temperature=0.0):
        answer = server(chunk, language, timestamps, temperature)
        if timestamps and temperature == 0.4:
            return ChunkTranscript(
                text=answer.text,
                language=answer.language,
                segments=answer.segments,
                avg_logprob=-1.38,
            )
        return answer

    transcript = _transcribe(audio, low_at_0_4)

    assert transcript["full_text"] == "speech the sampling made improbable"
    assert server.requests[-1] == (0, "en", "verbose_json", 0.4)


def test_a_chunk_judged_not_speech_names_its_answer_language_for_the_next(caplog):
    """As the server does for a whole file, the first chunk's answer names
    the language every later chunk is asked in, also when that chunk is
    judged not speech."""
    audio = _noise(45.0)

    def server(chunk, language, timestamps, temperature=0.0):
        requests.append((chunk.index, language, response_format(timestamps)))
        if chunk.index == 0:
            return ChunkTranscript(
                text=" Thank you.",
                language="en",
                segments=_segments((0.0, 2.0, " Thank you.")),
                avg_logprob=-1.4,
            )
        return ChunkTranscript(
            text=" Bonjour à tous.",
            language="fr",
            segments=_segments((0.5, len(chunk.samples) / RATE, " Bonjour à tous.")),
            avg_logprob=-0.2,
        )

    requests: list[tuple[int, str | None, str]] = []
    transcript = _transcribe(audio, server, language=None)

    assert requests == [
        (0, None, "verbose_json"),
        (0, "en", "json"),
        (1, "en", "verbose_json"),
    ]
    assert {key: transcript[key] for key in ("full_text", "language")} == {
        "full_text": "Bonjour à tous.",
        "language": "en",
    }


def test_an_answer_without_log_probabilities_is_never_judged_not_speech():
    audio = _noise(10.0)
    server = _Server(timed={0: [[(0.0, 10.0, " Thank you.")]]}, text={0: []})

    transcript = _transcribe(audio, server)

    assert server.requests == [(0, "en", "verbose_json", 0.0)]
    assert transcript["full_text"] == "Thank you."


def test_the_mean_log_probability_is_weighted_by_segment_duration():
    body = {
        "text": " a b c",
        "segments": [
            {"start": 0.0, "end": 1.0, "text": " a", "avg_logprob": -0.5},
            {"start": 1.0, "end": 4.0, "text": " b", "avg_logprob": -1.0},
            {"start": 4.0, "end": 4.0, "text": " c", "avg_logprob": -2.0},
            {"start": 4.0, "end": 5.0, "text": " d", "avg_logprob": None},
        ],
    }

    answer = lenient_chunk_answer(body, AudioChunk(0, 0, _noise(5.0)))

    assert answer.avg_logprob == pytest.approx(
        (1.0 * -0.5 + 3.0 * -1.0 + 0.02 * -2.0) / 4.02, abs=1e-12
    )
    assert segments_avg_logprob([{"start": 0.0, "end": 1.0, "text": " a"}]) is None
    assert segments_avg_logprob(None) is None
    assert [set(segment) for segment in answer.segments] == [
        {"start", "end", "text"}
    ] * 4


def _three_chunks_with_loop_on(looping: set[int]) -> tuple[np.ndarray, _Server]:
    audio = _noise(75.0)
    chunks = split_for_whisper(audio)
    assert len(chunks) == 3
    timed = {chunk.index: [[(0.0, 4.0, f" chunk {chunk.index}")]] for chunk in chunks}
    text = {
        chunk.index: list(LOOPS)
        if chunk.index in looping
        else [f" chunk {chunk.index}"]
        for chunk in chunks
    }
    return audio, _Server(timed=timed, text=text)


def test_a_looping_chunk_is_dropped_and_the_others_kept(caplog):
    audio, server = _three_chunks_with_loop_on({1})
    chunks = split_for_whisper(audio)

    with caplog.at_level(logging.WARNING, logger=LOGGER.name):
        transcript = _transcribe(audio, server, drop_garbled=True)

    ratios = [compression_ratio(loop) for loop in LOOPS]
    assert transcript == {
        "full_text": "chunk 0 chunk 2",
        "language": "en",
        "duration": 75.0,
        "segments": [
            {"start": 0.0, "end": 4.0, "text": "chunk 0"},
            {
                "start": chunks[2].start_s,
                "end": chunks[2].start_s + 4.0,
                "text": "chunk 2",
            },
        ],
        "voice_chunks": _heard(chunks),
        "dropped_chunks": [
            {
                "chunk_index": 1,
                "start_s": chunks[1].start_s,
                "end_s": chunks[1].end_s,
                "heard": "speech",
                "reason": "garbled",
                "compression_ratios": ratios,
            }
        ],
    }
    assert [
        record.getMessage()
        for record in caplog.records
        if "dropped from the transcript" in record.getMessage()
    ] == [
        f"clip.wav: chunk 1 ({chunks[1].start_s:.2f}-{chunks[1].end_s:.2f}s) came "
        "back unusable on all 6 attempts: 6 repetition loops (compression ratio "
        f"{', '.join(f'{ratio:.2f}' for ratio in ratios)}, above 2.4) and 0 "
        "empty: dropped from the transcript"
    ]
    assert [index for index, _, _, _ in server.requests].count(2) == 2


def test_a_transcript_with_no_looping_chunk_drops_none():
    audio, server = _three_chunks_with_loop_on(set())

    transcript = _transcribe(audio, server, drop_garbled=True)

    assert (transcript["full_text"], transcript["dropped_chunks"]) == (
        "chunk 0 chunk 1 chunk 2",
        [],
    )


def test_every_chunk_looping_fails_the_transcription_even_when_dropping():
    audio, server = _three_chunks_with_loop_on({0, 1, 2})
    chunks = split_for_whisper(audio)

    with pytest.raises(GarbledTranscriptError) as caught:
        _transcribe(audio, server, drop_garbled=True)

    assert (caught.value.chunk_index, caught.value.start_s, caught.value.end_s) == (
        2,
        chunks[2].start_s,
        75.0,
    )


def test_a_looping_chunk_fails_the_transcription_unless_dropping():
    audio, server = _three_chunks_with_loop_on({1})

    with pytest.raises(GarbledTranscriptError) as caught:
        _transcribe(audio, server)

    assert caught.value.chunk_index == 1
    assert [index for index, _, _, _ in server.requests] == [0, 0, 1] + [1] * 6


def _empty_second_chunk() -> tuple[np.ndarray, _Server]:
    """45 s in two chunks; every answer for the second comes back empty."""
    return _noise(45.0), _Server(
        timed={0: [[(0.5, 1.5, " first")]], 1: [[]] * 6},
        text={0: [" first"], 1: [""] * 6},
    )


def test_a_chunk_with_no_voice_is_heard_but_never_sent_and_has_no_text():
    audio, server = _three_chunks_with_loop_on(set())
    chunks = split_for_whisper(audio)
    events: list[tuple[str, int]] = []

    def detect_voice(chunk: AudioChunk) -> VoiceHeard:
        events.append(("heard", chunk.index))
        level = "none" if chunk.index == 1 else "speech"
        return VoiceHeard(level, *MEASURES[level])

    def transcribe_chunk(chunk, language, timestamps, temperature):
        events.append(("sent", chunk.index))
        return server(chunk, language, timestamps, temperature)

    transcript = transcribe_in_chunks(
        audio,
        transcribe_chunk,
        detect_voice,
        language="en",
        source="clip.wav",
        logger=LOGGER,
    )

    assert events == [
        ("heard", 0),
        ("sent", 0),
        ("sent", 0),
        ("heard", 1),
        ("heard", 2),
        ("sent", 2),
        ("sent", 2),
    ]
    assert transcript == {
        "full_text": "chunk 0 chunk 2",
        "language": "en",
        "duration": 75.0,
        "segments": [
            {"start": 0.0, "end": 4.0, "text": "chunk 0"},
            {
                "start": chunks[2].start_s,
                "end": chunks[2].start_s + 4.0,
                "text": "chunk 2",
            },
        ],
        "voice_chunks": _heard(chunks, {1: "none"}),
        "dropped_chunks": [],
    }


def test_audio_with_no_voice_anywhere_is_transcribed_empty_without_a_request():
    audio, server = _three_chunks_with_loop_on(set())
    nowhere = {0: "none", 1: "none", 2: "none"}

    transcript = _transcribe(audio, server, language=None, levels=nowhere)

    assert server.requests == []
    assert transcript == {
        "full_text": "",
        "language": "unknown",
        "duration": 75.0,
        "segments": [],
        "voice_chunks": _heard(split_for_whisper(audio), nowhere),
        "dropped_chunks": [],
    }


def test_each_chunk_logs_what_the_detector_heard(caplog):
    audio, server = _three_chunks_with_loop_on(set())
    chunks = split_for_whisper(audio)

    with caplog.at_level(logging.INFO, logger=LOGGER.name):
        _transcribe(audio, server, levels={0: "voice", 1: "none"})

    assert [
        record.getMessage()
        for record in caplog.records
        if " heard " in record.getMessage()
    ] == [
        f"clip.wav: chunk 0 (0.00-{chunks[0].end_s:.2f}s) heard voice (voiced "
        "1.120 s, clear 1.088 s, speech or singing in 0.5850 of it)",
        f"clip.wav: chunk 1 ({chunks[1].start_s:.2f}-{chunks[1].end_s:.2f}s) heard "
        "none (voiced 0.000 s, clear 0.000 s, speech or singing in 0.2594 of it)",
        f"clip.wav: chunk 2 ({chunks[2].start_s:.2f}-75.00s) heard speech (voiced "
        "3.168 s, clear 2.944 s, speech or singing in 0.5033 of it)",
    ]


@pytest.mark.parametrize("drop_garbled", [False, True])
def test_a_faint_voice_that_loops_is_dropped_whatever_the_caller_asked(
    drop_garbled, caplog
):
    audio, server = _three_chunks_with_loop_on({1})
    chunks = split_for_whisper(audio)
    ratios = [compression_ratio(loop) for loop in LOOPS]

    with caplog.at_level(logging.WARNING, logger=LOGGER.name):
        transcript = _transcribe(
            audio, server, levels={1: "voice"}, drop_garbled=drop_garbled
        )

    assert (transcript["full_text"], transcript["voice_chunks"]) == (
        "chunk 0 chunk 2",
        _heard(chunks, {1: "voice"}),
    )
    assert transcript["dropped_chunks"] == [
        {
            "chunk_index": 1,
            "start_s": chunks[1].start_s,
            "end_s": chunks[1].end_s,
            "heard": "voice",
            "reason": "garbled",
            "compression_ratios": ratios,
        }
    ]
    assert [
        record.getMessage()
        for record in caplog.records
        if "dropped from the transcript" in record.getMessage()
    ] == [
        f"clip.wav: chunk 1 ({chunks[1].start_s:.2f}-{chunks[1].end_s:.2f}s) came "
        "back unusable on all 6 attempts: 6 repetition loops (compression ratio "
        f"{', '.join(f'{ratio:.2f}' for ratio in ratios)}, above 2.4) and 0 "
        "empty: dropped from the transcript"
    ]
    assert [index for index, _, _, _ in server.requests] == [0, 0] + [1] * 7 + [2, 2]


def test_a_faint_voice_coming_back_empty_is_dropped(caplog):
    audio, server = _empty_second_chunk()
    chunk = split_for_whisper(audio)[1]

    with caplog.at_level(logging.WARNING, logger=LOGGER.name):
        transcript = _transcribe(audio, server, levels={1: "voice"})

    assert transcript == {
        "full_text": "first",
        "language": "en",
        "duration": 45.0,
        "segments": [{"start": 0.5, "end": 1.5, "text": "first"}],
        "voice_chunks": [
            {
                "chunk_index": 0,
                "start_s": 0.0,
                "end_s": chunk.start_s,
                "heard": "speech",
            },
            {
                "chunk_index": 1,
                "start_s": chunk.start_s,
                "end_s": 45.0,
                "heard": "voice",
            },
        ],
        "dropped_chunks": [
            {
                "chunk_index": 1,
                "start_s": chunk.start_s,
                "end_s": 45.0,
                "heard": "voice",
                "reason": "empty",
                "compression_ratios": [],
            }
        ],
    }
    assert [
        record.getMessage()
        for record in caplog.records
        if "dropped from the transcript" in record.getMessage()
    ] == [
        f"clip.wav: chunk 1 ({chunk.start_s:.2f}-45.00s, loudest frame "
        f"{chunk.loudest_frame_dbfs:.1f} dBFS) carries sound but came back with "
        "an empty transcript on all 6 attempts: dropped from the transcript"
    ]
    assert server.requests == [
        (0, "en", "verbose_json", 0.0),
        (0, "en", "json", 0.0),
    ] + [
        (1, "en", fmt, t)
        for t in FALLBACK_TEMPERATURES
        for fmt in ("verbose_json", "json")
    ]


def test_clear_speech_coming_back_empty_raises_even_when_dropping():
    audio, server = _empty_second_chunk()

    with pytest.raises(EmptyTranscriptError) as caught:
        _transcribe(audio, server, drop_garbled=True)

    assert (caught.value.chunk_index, caught.value.end_s) == (1, 45.0)


def test_audio_whose_only_voice_is_faint_and_unusable_has_an_empty_transcript():
    audio, server = _three_chunks_with_loop_on({0})
    chunks = split_for_whisper(audio)
    levels = {0: "voice", 1: "none", 2: "none"}

    transcript = _transcribe(audio, server, language=None, levels=levels)

    assert transcript == {
        "full_text": "",
        "language": "unknown",
        "duration": 75.0,
        "segments": [],
        "voice_chunks": _heard(chunks, levels),
        "dropped_chunks": [
            {
                "chunk_index": 0,
                "start_s": 0.0,
                "end_s": chunks[0].end_s,
                "heard": "voice",
                "reason": "garbled",
                "compression_ratios": [compression_ratio(loop) for loop in LOOPS],
            }
        ],
    }
    assert [index for index, _, _, _ in server.requests] == [0] * 7


@pytest.mark.parametrize(
    ("looping", "levels", "raised_for"),
    [
        # Chunks with no voice were never sent, so they keep nothing.
        ({0}, {1: "none", 2: "none"}, 0),
        # The error is the clear speech chunk's, whichever was dropped last.
        ({0, 1}, {1: "voice", 2: "none"}, 0),
        ({0, 1, 2}, {0: "voice", 2: "voice"}, 1),
    ],
)
def test_dropped_clear_speech_fails_the_transcription_when_nothing_sent_was_kept(
    looping, levels, raised_for
):
    audio, server = _three_chunks_with_loop_on(looping)
    chunks = split_for_whisper(audio)

    with pytest.raises(GarbledTranscriptError) as caught:
        _transcribe(audio, server, levels=levels, drop_garbled=True)

    assert (caught.value.chunk_index, caught.value.start_s, caught.value.end_s) == (
        raised_for,
        chunks[raised_for].start_s,
        chunks[raised_for].end_s,
    )
    assert [index for index, _, _, _ in server.requests] == [
        index for index in sorted(looping) for _ in range(7)
    ]


def _judged_not_speech(server: _Server, chunks: set[int]):
    """``server`` answering every request for ``chunks`` with an improbable
    phrase (mean log-probability -1.4), which is judged not speech."""

    def answer(chunk, language, timestamps, temperature=0.0):
        if chunk.index not in chunks:
            return server(chunk, language, timestamps, temperature)
        server.requests.append(
            (chunk.index, language, response_format(timestamps), temperature)
        )
        return ChunkTranscript(
            text=" Thank you.",
            language="en",
            segments=_segments((0.0, 2.0, " Thank you.")),
            avg_logprob=-1.4,
        )

    return answer


@pytest.mark.parametrize("level", ["voice", "speech"])
def test_a_chunk_sent_and_judged_not_speech_is_listed_as_dropped(level):
    audio, server = _three_chunks_with_loop_on(set())
    chunks = split_for_whisper(audio)

    transcript = _transcribe(audio, _judged_not_speech(server, {1}), levels={1: level})

    assert transcript == {
        "full_text": "chunk 0 chunk 2",
        "language": "en",
        "duration": 75.0,
        "segments": [
            {"start": 0.0, "end": 4.0, "text": "chunk 0"},
            {
                "start": chunks[2].start_s,
                "end": chunks[2].start_s + 4.0,
                "text": "chunk 2",
            },
        ],
        "voice_chunks": _heard(chunks, {1: level}),
        "dropped_chunks": [
            {
                "chunk_index": 1,
                "start_s": chunks[1].start_s,
                "end_s": chunks[1].end_s,
                "heard": level,
                "reason": "not_speech",
                "compression_ratios": [],
            }
        ],
    }
    assert whisper_transcription.DROPPED_NOT_SPEECH == "not_speech"
    assert server.requests == [
        (index, "en", fmt, 0.0)
        for index in (0, 1, 2)
        for fmt in ("verbose_json", "json")
    ]


@pytest.mark.parametrize("level", ["voice", "speech"])
def test_audio_whose_only_voice_is_judged_not_speech_has_an_empty_transcript(level):
    audio, server = _three_chunks_with_loop_on(set())
    chunks = split_for_whisper(audio)
    levels = {0: level, 1: "none", 2: "none"}

    transcript = _transcribe(
        audio, _judged_not_speech(server, {0}), language=None, levels=levels
    )

    assert transcript == {
        "full_text": "",
        "language": "en",
        "duration": 75.0,
        "segments": [],
        "voice_chunks": _heard(chunks, levels),
        "dropped_chunks": [
            {
                "chunk_index": 0,
                "start_s": 0.0,
                "end_s": chunks[0].end_s,
                "heard": level,
                "reason": "not_speech",
                "compression_ratios": [],
            }
        ],
    }
    assert server.requests == [(0, None, "verbose_json", 0.0), (0, "en", "json", 0.0)]


def test_dropped_clear_speech_beside_a_chunk_judged_not_speech_does_not_fail():
    """The transcription fails when every chunk sent came back unusable; a
    chunk judged not speech was answered."""
    audio, server = _three_chunks_with_loop_on({0})
    chunks = split_for_whisper(audio)
    levels = {1: "voice", 2: "none"}

    transcript = _transcribe(
        audio, _judged_not_speech(server, {1}), levels=levels, drop_garbled=True
    )

    assert transcript == {
        "full_text": "",
        "language": "en",
        "duration": 75.0,
        "segments": [],
        "voice_chunks": _heard(chunks, levels),
        "dropped_chunks": [
            {
                "chunk_index": 0,
                "start_s": 0.0,
                "end_s": chunks[0].end_s,
                "heard": "speech",
                "reason": "garbled",
                "compression_ratios": [compression_ratio(loop) for loop in LOOPS],
            },
            {
                "chunk_index": 1,
                "start_s": chunks[1].start_s,
                "end_s": chunks[1].end_s,
                "heard": "voice",
                "reason": "not_speech",
                "compression_ratios": [],
            },
        ],
    }


def test_a_detector_that_fails_stops_the_transcription_before_its_chunk_is_sent():
    audio, server = _three_chunks_with_loop_on(set())

    def detect_voice(chunk: AudioChunk) -> VoiceHeard:
        if chunk.index == 1:
            raise ConnectionError("detector down")
        return VoiceHeard("speech", *MEASURES["speech"])

    with pytest.raises(ConnectionError, match="^detector down$"):
        transcribe_in_chunks(
            audio,
            server,
            detect_voice,
            language="en",
            source="clip.wav",
            logger=LOGGER,
            drop_garbled=True,
        )

    assert [index for index, _, _, _ in server.requests] == [0, 0]


def test_a_level_that_is_not_one_of_the_three_is_refused():
    with pytest.raises(ValueError) as caught:
        VoiceHeard("maybe", 0.0, 0.0, 0.0)

    assert str(caught.value) == (
        "heard must be one of ['none', 'voice', 'speech'], got 'maybe'"
    )


class _WindowServer:
    """Answers the whole chunk with ``chunk_answer`` and each phrase window,
    told apart by where its audio starts in the chunk, with
    ``windows[start_s]`` (text, mean log-probability); records every request
    as (format, temperature, window start or None for the chunk)."""

    def __init__(self, chunk_answer, windows, json_text=""):
        self.chunk_answer = chunk_answer
        self.windows = windows
        self.json_text = json_text
        self.requests: list[tuple[str, float, float | None]] = []

    def __call__(self, chunk, language, timestamps, temperature=0.0):
        whole = chunk.start_sample == 0 and len(chunk.samples) == self.length
        offset = None if whole else round(chunk.start_sample / RATE, 2)
        self.requests.append((response_format(timestamps), temperature, offset))
        if whole:
            if timestamps:
                return self.chunk_answer
            return ChunkTranscript(text=self.json_text, language=None, segments=[])
        text, logprob = self.windows[offset]
        return ChunkTranscript(
            text=text,
            language="en",
            segments=_segments((0.0, len(chunk.samples) / RATE, text)),
            avg_logprob=logprob,
        )


def _spanning(text: str, seconds: float, logprob: float) -> ChunkTranscript:
    return ChunkTranscript(
        text=text,
        language="en",
        segments=_segments((0.0, seconds, text)),
        avg_logprob=logprob,
    )


def _transcribed_with_windows(server, seconds, caplog):
    server.length = round(seconds * RATE)
    with caplog.at_level(logging.WARNING, logger=LOGGER.name):
        transcript = _transcribe(_noise(seconds), server)
    return transcript, [
        record.getMessage()
        for record in caplog.records
        if "not speech" in record.getMessage()
        or "json answers alone" in record.getMessage()
    ]


def test_phrase_windows_cover_the_chunk_every_hop():
    whole = AudioChunk(3, 16000, _noise(29.4))
    short = AudioChunk(0, 0, _noise(5.7))

    assert [
        (window.index, window.start_s, round(window.end_s, 2))
        for window in phrase_windows(whole)
    ] == [
        (3, 1.0 + start, round(1.0 + start + PHRASE_WINDOW_S, 2))
        for start in (0.0, 2.5, 5.0, 7.5, 10.0, 12.5, 15.0, 17.5)
    ] + [(3, 20.4, 30.4)]
    assert [(w.start_s, round(w.end_s, 2)) for w in phrase_windows(short)] == [
        (0.0, 3.2),
        (2.5, 5.7),
    ]


def test_music_captions_are_no_speech_words():
    assert [speech_words(text) for text in ("Музыка", " Music", "Müzik", "Go!")] == [
        [],
        [],
        [],
        ["go"],
    ]


# Music answered as "Thank you." in one segment spanning the chunk, at a
# probable -0.42; windows say it only 10.0 s and 19.1 s in, further apart than
# half a window (Elephant Dream's chunk 20 on the cluster's server).
THANK_YOU_WINDOWS = {
    0.0: (" Music", -1.19),
    2.5: (" Music", -0.51),
    5.0: (" .", -1.07),
    7.5: (" Music", -1.07),
    10.0: (" Thank you.", -0.56),
    12.5: (" Music", -0.98),
    15.0: (" .", -0.47),
    17.5: (" .", -1.03),
    19.1: (" Thank you.", -0.55),
}


def test_a_spanning_phrase_no_two_nearby_windows_say_is_not_speech(caplog):
    server = _WindowServer(_spanning(" Thank you.", 29.1, -0.42), THANK_YOU_WINDOWS)

    transcript, decisions = _transcribed_with_windows(server, 29.1, caplog)

    assert (transcript["full_text"], transcript["segments"]) == ("", [])
    assert server.requests == [
        ("verbose_json", 0.0, None),
        ("json", 0.0, None),
    ] + [("verbose_json", 0.0, start) for start in THANK_YOU_WINDOWS]
    assert decisions == [
        "clip.wav: chunk 0 (0.00-29.10s) timed answer ' Thank you.' at temperature "
        "0.0 spans the chunk in one segment and no two nearby windows say it: "
        "not speech, kept no text"
    ]


def test_a_spanning_phrase_two_nearby_windows_say_is_kept(caplog):
    """A line under a score ("Follow me!", Elephant Dream's chunk 3): the
    first windows say it at -0.47 and -0.40, and no more are asked."""
    windows = {0.0: (" Follow me!", -0.47), 2.5: (" Follow me!", -0.4)}
    server = _WindowServer(
        _spanning(" Follow me!", 29.4, -0.82), windows, json_text=" Follow me!"
    )

    transcript, decisions = _transcribed_with_windows(server, 29.4, caplog)

    assert transcript["segments"] == _segments((0.0, 29.4, "Follow me!"))
    assert server.requests == [
        ("verbose_json", 0.0, None),
        ("json", 0.0, None),
        ("verbose_json", 0.0, 0.0),
        ("verbose_json", 0.0, 2.5),
    ]
    assert decisions == []


def test_windows_saying_the_phrase_improbably_do_not_make_it_speech(caplog):
    windows = {start: (" Thank you.", -1.2) for start in THANK_YOU_WINDOWS}
    server = _WindowServer(_spanning(" Thank you.", 29.1, -0.42), windows)

    transcript, _ = _transcribed_with_windows(server, 29.1, caplog)

    assert (transcript["full_text"], len(server.requests)) == ("", 11)


def test_a_short_json_phrase_refuting_an_improbable_timed_one_needs_windows(caplog):
    """Big Buck Bunny's chunk 0: timed "*Dramatic Music*" at -1.69, json
    "Oh", which no window says."""
    windows = {start: (" *music*", -1.29) for start in THANK_YOU_WINDOWS}
    windows[19.1] = (" *gunshot*", -0.52)
    server = _WindowServer(
        _spanning(" *Dramatic Music*", 29.1, -1.69), windows, json_text=" Oh"
    )

    transcript, decisions = _transcribed_with_windows(server, 29.1, caplog)

    assert (transcript["full_text"], transcript["segments"]) == ("", [])
    assert server.requests == [
        ("verbose_json", 0.0, None),
        ("json", 0.0, None),
    ] + [("verbose_json", 0.0, start) for start in THANK_YOU_WINDOWS]
    assert decisions == [
        "clip.wav: chunk 0 (0.00-29.10s) timed answer ' *Dramatic Music*' at "
        "temperature 0.0 has mean log-probability -1.69 < -1.0 and the json "
        "answer carries no other speech: not speech, kept no text"
    ]


def test_a_short_json_phrase_two_nearby_windows_say_refutes(caplog):
    """Elephant Dream's chunk 4: timed "*Sexy music*" at -1.75; the json
    answer "Listen." five times is what windows 12.5 s and 17.5 s in say."""
    windows = {
        0.0: (" Oh", -1.32),
        2.5: (" .", -1.01),
        5.0: (" Oh, my God.", -1.29),
        7.5: (" .", -1.27),
        10.0: (" - -", -1.46),
        12.5: (" Hurry now!  Listen!  Oh!", -0.51),
        15.0: (" Let's go.  Let's go.", -0.23),
        17.5: (" Listen.  Listen.  Listen.", -0.26),
    }
    listen = " Listen. Listen. Listen. Listen. Listen."
    server = _WindowServer(
        _spanning(" *Sexy music*", 29.4, -1.75), windows, json_text=listen
    )

    transcript, decisions = _transcribed_with_windows(server, 29.4, caplog)

    assert transcript["segments"] == _segments((0.0, 29.4, " ".join(listen.split())))
    assert server.requests[-1] == ("verbose_json", 0.0, 17.5)
    assert len(server.requests) == 10
    assert decisions == [
        "clip.wav: chunk 0 (0.00-29.40s) timed answer ' *Sexy music*' at "
        "temperature 0.0 has mean log-probability -1.75 < -1.0 but the json "
        "answer carries other speech (0.00): transcribed from json answers alone"
    ]


CUT_SHORT = Path(__file__).parent / "fixtures" / "vllm_whisper_cut_short_json.json"


@pytest.mark.parametrize("opening_words", [1, 18])
def test_a_json_answer_cut_short_of_a_timed_loop_counts_as_that_loop(
    opening_words, caplog
):
    """v_-vnSFKJNB94 chunk 1 on the cluster's server: in one run the json
    answer at 0.0 was " The", in another the first 18 words, of the 104-word
    timed loop asked with it; in the rest it looped in json too and the chunk
    raised."""
    recorded = json.loads(CUT_SHORT.read_text())
    timed = {float(t): text for t, text in recorded["timed"].items()}
    untimed = {float(t): text for t, text in recorded["json"].items()}
    untimed[0.0] = " " + " ".join(timed[0.0].split()[:opening_words])
    requests: list[tuple[str, float]] = []

    def server(chunk, language, timestamps, temperature=0.0):
        requests.append((response_format(timestamps), temperature))
        if not timestamps:
            return ChunkTranscript(untimed[temperature], None, [])
        text = timed[temperature]
        return ChunkTranscript(
            text, "en", _segments((0.0, 10.0, text), (10.0, 29.0, text))
        )

    with (
        caplog.at_level(logging.WARNING, logger=LOGGER.name),
        pytest.raises(GarbledTranscriptError) as caught,
    ):
        _transcribe(_noise(29.0), server)

    assert compression_ratio(untimed[0.0]) < GARBLED_COMPRESSION_RATIO
    assert caught.value.compression_ratios[0] == compression_ratio(timed[0.0])
    assert [
        record.getMessage()
        for record in caplog.records
        if "cut short" in record.getMessage()
    ][0] == (
        f"clip.wav: chunk 0 (0.00-29.00s) json answer {untimed[0.0]!r} on "
        "attempt 1 of 6 at temperature 0.0 is a timed repetition loop cut short"
    )
    assert requests[:2] == [("verbose_json", 0.0), ("json", 0.0)]


def test_a_spanning_phrase_asked_above_0_2_is_checked_against_windows(caplog):
    """Big Buck Bunny's chunk 18: the timed answers at 0.0 and 0.2 are
    empty, the one at 0.4 is "Thank you." over the whole chunk, and the json
    answer is "¶¶"."""
    windows = {start: (" ¶¶", -0.3) for start in THANK_YOU_WINDOWS}
    answers = iter(
        [
            ChunkTranscript("", "en", [], None),
            ChunkTranscript("", "en", [], None),
            _spanning(" Thank you.", 29.1, -0.61),
        ]
    )
    server = _WindowServer(None, windows, json_text=" ¶¶")

    def timed_in_turn(chunk, language, timestamps, temperature=0.0):
        if chunk.start_sample == 0 and len(chunk.samples) == server.length:
            server.requests.append((response_format(timestamps), temperature, None))
            if timestamps:
                return next(answers)
            return ChunkTranscript(" ¶¶", None, [])
        return server(chunk, language, timestamps, temperature)

    timed_in_turn.length = server.length = round(29.1 * RATE)
    with caplog.at_level(logging.WARNING, logger=LOGGER.name):
        transcript = _transcribe(_noise(29.1), timed_in_turn)

    assert (transcript["full_text"], transcript["segments"]) == ("", [])
    assert server.requests[:4] == [
        ("verbose_json", 0.0, None),
        ("json", 0.0, None),
        ("verbose_json", 0.2, None),
        ("verbose_json", 0.4, None),
    ]
    assert server.requests[4:] == [
        ("verbose_json", 0.0, start) for start in THANK_YOU_WINDOWS
    ]


def test_a_spanning_timed_answer_is_not_checked_when_the_json_one_says_more(caplog):
    """A game stream (v_-uJnucdW6DY chunk 6): the json answer at 0.0 is the
    commentary; the timed answer at 0.0 looped and the one at 0.2 is
    "*Dramatic music*" over the whole chunk. No window is asked."""
    commentary = (
        " Alright. Ah! Bring your ankle! What's the point of the last hit?"
        " There you go! Oh, good kiss!"
    )
    answers = iter(
        [
            ChunkTranscript(
                " *Squeak* Alright." * 40,
                "en",
                _segments((0.0, 2.0, " *Squeak*"), (2.0, 29.5, " Alright.")),
                -0.27,
            ),
            _spanning(" *Dramatic music*", 29.5, -1.94),
        ]
    )
    requests: list[tuple[str, float, int]] = []

    def server(chunk, language, timestamps, temperature=0.0):
        requests.append((response_format(timestamps), temperature, len(chunk.samples)))
        if timestamps:
            return next(answers)
        return ChunkTranscript(commentary, None, [])

    with caplog.at_level(logging.WARNING, logger=LOGGER.name):
        transcript = _transcribe(_noise(29.5), server)

    whole = round(29.5 * RATE)
    assert requests == [
        ("verbose_json", 0.0, whole),
        ("json", 0.0, whole),
        ("verbose_json", 0.2, whole),
    ]
    assert transcript["full_text"] == " ".join(commentary.split())
