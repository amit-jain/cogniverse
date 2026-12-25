"""A short description of each video chunk, written by a vision chat model.

The model sees frames spread evenly over the chunk, up to the video's last
frame, in one request to an
OpenAI-compatible ``/v1/chat/completions`` endpoint and answers with what the
chunk shows. A chunk whose description fails fails the video: a chunk stored
without one would read as a chunk that shows nothing. The failure keeps its
cause, so an outage of the service is retried and a refused request is not.
"""

import base64
import logging
import subprocess
import threading
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import requests

from cogniverse_core.common.models.model_loaders import FFMPEG_THREADS
from cogniverse_core.ingestion.exceptions import is_transient_failure
from cogniverse_foundation.config.inference_auth import inference_headers

from ..processor_base import BaseProcessor
from .served_model import resolve_served_model_id

CHUNK_DESCRIPTION_FRAMES = 4
CHUNK_DESCRIPTION_MAX_TOKENS = 160
CHUNK_DESCRIPTION_FRAME_SIDE = 448
CHUNK_DESCRIPTION_PROMPT = (
    "These are {frames} frames, in order, from one {seconds:.0f}-second part of "
    "a video. In 2 or 3 sentences say what is shown and what happens: the "
    "people, objects, actions, setting and any visible text. State only what "
    "the frames show."
)
_ATTEMPTS = 2


class ChunkDescriptionError(RuntimeError):
    """One or more chunks of a video could not be described."""


def frame_times(start_time: float, end_time: float, frames: int) -> list[float]:
    """The middle of each of ``frames`` equal parts of a time range."""
    step = (end_time - start_time) / frames
    return [start_time + step * (index + 0.5) for index in range(frames)]


def picture_end(video_path: Path) -> float:
    """The second the video's last frame ends at; a file's sound can run on
    after it."""
    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "packet=pts_time,duration_time",
            "-of",
            "csv=p=0",
            str(video_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    ends = []
    for line in result.stdout.splitlines():
        pts, _, length = line.partition(",")
        if pts not in ("", "N/A"):
            ends.append(float(pts) + (0.0 if length in ("", "N/A") else float(length)))
    if result.returncode != 0 or not ends:
        raise ChunkDescriptionError(
            f"no video frames in {video_path}: "
            f"{result.stderr.strip() or 'ffprobe listed none'}"
        )
    return max(ends)


def frame_jpeg(video_path: Path, at: float) -> bytes:
    """The video's frame at ``at`` seconds as a JPEG no wider than
    ``CHUNK_DESCRIPTION_FRAME_SIDE``."""
    result = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-threads",
            str(FFMPEG_THREADS),
            "-ss",
            f"{at:.3f}",
            "-i",
            str(video_path),
            "-frames:v",
            "1",
            "-vf",
            f"scale='min({CHUNK_DESCRIPTION_FRAME_SIDE},iw)':-2",
            "-f",
            "image2",
            "-c:v",
            "mjpeg",
            "-q:v",
            "4",
            "-threads",
            str(FFMPEG_THREADS),
            "-",
        ],
        capture_output=True,
        check=False,
    )
    if result.returncode != 0 or not result.stdout:
        raise ChunkDescriptionError(
            f"no frame at {at:.3f}s of {video_path}: "
            f"{result.stderr.decode(errors='replace').strip() or 'ffmpeg wrote nothing'}"
        )
    return result.stdout


class ChunkDescriptionProcessor(BaseProcessor):
    """Describes the chunks of one video, at most ``in_flight`` at a time."""

    PROCESSOR_NAME = "chunk_description"

    def __init__(
        self,
        logger: logging.Logger,
        endpoint: str,
        service_name: str,
        frames: int = CHUNK_DESCRIPTION_FRAMES,
        in_flight: int = 2,
        timeout: float = 120.0,
    ):
        super().__init__(logger)
        self.endpoint = endpoint.rstrip("/")
        self.service_name = service_name
        self.frames = frames
        self.in_flight = max(1, in_flight)
        self.timeout = timeout
        self._model: str | None = None
        self._model_lock = threading.Lock()

    @classmethod
    def from_config(
        cls, config: dict[str, Any], logger: logging.Logger
    ) -> "ChunkDescriptionProcessor":
        endpoint = config.get("endpoint")
        if not endpoint:
            raise ValueError(
                "ChunkDescriptionProcessor requires an 'endpoint': name the "
                "service under the profile's inference_services.description"
            )
        return cls(
            logger=logger,
            endpoint=endpoint,
            service_name=config["service_name"],
            frames=config.get("frames", CHUNK_DESCRIPTION_FRAMES),
            in_flight=config.get("in_flight", 2),
            timeout=config.get("timeout", 120.0),
        )

    @property
    def cache_identity(self) -> str:
        """What a cached description depends on besides the video."""
        return f"{self.endpoint}#chunks:{self.frames}"

    def process(self, *args, **kwargs) -> Any:
        return self.describe_chunks(*args, **kwargs)

    def _base(self) -> str:
        return self.endpoint.split("/v1")[0] + "/v1"

    def _headers(self) -> Mapping[str, str]:
        parsed = urlsplit(self._base())
        return inference_headers(urlunsplit((parsed.scheme, parsed.netloc, "", "", "")))

    def _served_model(self) -> str:
        with self._model_lock:
            if self._model is None:
                self._model = resolve_served_model_id(
                    self._base(),
                    service_name=self.service_name,
                    headers=self._headers(),
                    logger=self.logger,
                )
            return self._model

    def _describe(
        self,
        video_path: Path,
        segment: dict[str, Any],
        model: str,
        last_frame_ends: float,
    ) -> str:
        start, chunk_end = float(segment["start_time"]), float(segment["end_time"])
        end = min(chunk_end, last_frame_ends)
        if end <= start:
            raise ChunkDescriptionError(
                f"no picture in {start:g}-{chunk_end:g}s of {video_path.name}: "
                f"its last frame ends at {last_frame_ends:.1f}s"
            )
        content: list[dict[str, Any]] = [
            {
                "type": "text",
                "text": CHUNK_DESCRIPTION_PROMPT.format(
                    frames=self.frames, seconds=end - start
                ),
            }
        ]
        for at in frame_times(start, end, self.frames):
            encoded = base64.b64encode(frame_jpeg(video_path, at)).decode("ascii")
            content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{encoded}"},
                }
            )
        response = requests.post(
            f"{self._base()}/chat/completions",
            json={
                "model": model,
                "messages": [{"role": "user", "content": content}],
                "max_tokens": CHUNK_DESCRIPTION_MAX_TOKENS,
                "temperature": 0.2,
            },
            timeout=self.timeout,
            headers=self._headers(),
        )
        if response.status_code != 200:
            raise requests.HTTPError(
                f"{self.service_name} at {self.endpoint} answered "
                f"{response.status_code}: {response.text[:200]}",
                response=response,
            )
        text = " ".join(
            (response.json()["choices"][0]["message"]["content"] or "").split()
        )
        if not text:
            raise ChunkDescriptionError(
                f"{self.service_name} at {self.endpoint} wrote no description"
            )
        return text

    def _describe_with_retry(
        self,
        video_path: Path,
        segment: dict[str, Any],
        model: str,
        last_frame_ends: float,
    ) -> str | Exception:
        failure: Exception = ChunkDescriptionError("not attempted")
        for _ in range(_ATTEMPTS):
            try:
                return self._describe(video_path, segment, model, last_frame_ends)
            except Exception as exc:  # reported by describe_chunks with its chunk
                failure = exc
        return failure

    def describe_chunks(
        self, video_path: Path, segments: list[dict[str, Any]]
    ) -> dict[str, Any]:
        """``{"video_id", "descriptions": {<segment_id>: text}}`` for every
        chunk. Raises ``ChunkDescriptionError`` naming each chunk that could
        not be described after ``_ATTEMPTS`` tries, and before any request
        when the file has no video frames."""
        video_path = Path(video_path)
        if not segments:
            return {}
        last_frame_ends = picture_end(video_path)
        model = self._served_model()
        with ThreadPoolExecutor(min(self.in_flight, len(segments))) as pool:
            outcomes = list(
                pool.map(
                    lambda segment: self._describe_with_retry(
                        video_path, segment, model, last_frame_ends
                    ),
                    segments,
                )
            )
        failed = [
            (segment, outcome)
            for segment, outcome in zip(segments, outcomes, strict=True)
            if isinstance(outcome, Exception)
        ]
        if failed:
            named = "; ".join(
                f"segment {segment['segment_id']} "
                f"({segment['start_time']:g}-{segment['end_time']:g}s): "
                f"{type(failure).__name__}: {failure}"
                for segment, failure in failed
            )
            # Another attempt at the video can succeed only when every failed
            # chunk's failure is transient, so a permanent one is the cause.
            failures = [failure for _, failure in failed]
            cause = next(
                (f for f in failures if not is_transient_failure(f)), failures[0]
            )
            raise ChunkDescriptionError(
                f"{len(failed)} of {len(segments)} chunks of {video_path.name} "
                f"were not described: {named}"
            ) from cause
        return {
            "video_id": video_path.stem,
            "descriptions": {
                str(segment["segment_id"]): outcome
                for segment, outcome in zip(segments, outcomes, strict=True)
            },
        }

    def cleanup(self):
        self._model = None
