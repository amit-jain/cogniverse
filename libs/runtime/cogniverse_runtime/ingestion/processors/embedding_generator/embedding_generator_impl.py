#!/usr/bin/env python3
"""
Generic Embedding Generator - Unified processing for all segment types.

This module provides a simplified, strategy-driven embedding generator that handles
all video processing profiles through a single generic method.
"""

import functools
import logging
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from cogniverse_core.common.models.model_loaders import (
    OMNI_CODE_WINDOW_CHARS,
    OMNI_EMBED_LOADER,
    PPLX_EMBED_LOADER,
    PPLX_PAGE_LOADER,
    char_windows,
)
from cogniverse_core.ingestion.exceptions import (
    EmbeddingGenerationError,
    SegmentFailures,
    failure_record,
    is_transient_failure,
)
from cogniverse_sdk.document import ContentType, Document, ProcessingStatus

from ...document_text import SECTION_SEPARATOR, piece_context, piece_position
from ..single_vector_processor import spoken_between
from .embedding_generator import (
    WINDOW_CHARACTERS,
    WINDOW_SECONDS,
    BaseEmbeddingGenerator,
    EmbeddingResult,
    fed_window,
)
from .token_pooling import pool_document_tokens

# Most documents held before a feed when a source becomes one document per
# frame, chunk, page or window.
FEED_BATCH_SIZE = 50
# Characters of the text ahead sent with a context line when a piece is cut.
# Several windows of the document models: about 1,300 characters for LateOn and
# EmbeddingGemma 2, 6,000 for pplx-embed.
TEXT_WINDOW_LOOKAHEAD_CHARS = 16384


class FeedBatches:
    """A source's documents, fed FEED_BATCH_SIZE at a time, so a source that
    becomes many documents never holds more than one batch. ``feed`` records
    the documents the backend rejects into ``errors``."""

    def __init__(self, feed: Callable[..., int], errors: list):
        self._feed = feed
        self._errors = errors
        self._batch: list[Document] = []
        self.fed = 0

    def add(self, document: Document) -> bool:
        """Queue ``document``; feed the batch once it is full. True when this
        call fed."""
        self._batch.append(document)
        if len(self._batch) < FEED_BATCH_SIZE:
            return False
        self.flush()
        return True

    def flush(self) -> None:
        """Feed whatever is queued."""
        if self._batch:
            batch, self._batch = self._batch, []
            self.fed += self._feed(batch, errors=self._errors)


class EmbeddingGeneratorImpl(BaseEmbeddingGenerator):
    """
    Embedding generator that processes all segment types uniformly.

    Key principle: All processing follows the same pattern:
    1. Iterate over segments (frames/chunks/windows)
    2. Generate embeddings for each segment
    3. Create Document objects
    4. Feed to backend

    The only differences are:
    - How segments are defined (frames vs chunks)
    - Whether to create one doc per segment or one doc for all
    - What metadata to include
    """

    def __init__(
        self,
        config: dict[str, Any],
        logger: logging.Logger | None = None,
        backend_client: Any = None,
    ):
        super().__init__(config, logger)

        self.profile_config = config
        self.model_name = self.profile_config.get("embedding_model")
        if not self.model_name:
            raise ValueError(
                f"Profile config missing 'embedding_model'. "
                f"Got keys: {sorted(self.profile_config.keys())}"
            )
        self.backend_client = backend_client
        self.schema_name = self.profile_config.get("schema_name")

        # Storage mode determines if we create one doc per segment or one doc total
        self.storage_mode = self.profile_config.get("storage_mode", "multi_doc")

        # Profiles set it under model_config (configs/config.json).
        self._token_pool_factor = (self.profile_config.get("model_config") or {}).get(
            "token_pool_factor"
        )

        # Model and processor
        self.model = None
        self.processor = None
        self.segment_loader = None
        self.colbert_model = None
        self.text_embedder = None

        # Per-thread cv2 capture cache: concurrent video threads share this
        # instance, so a global capture attribute was released mid-read by a
        # peer thread opening a different file. Thread-local storage gives each
        # worker its own handle. The lock guards the lazy model load so two
        # threads don't load weights concurrently.
        self._tls = threading.local()
        self._model_load_lock = threading.Lock()

        # Load model if needed
        if self._should_load_model():
            self._load_model()

    @property
    def _segment_embedder(self):
        """Loader that embeds a whole video segment in one remote call.

        EmbeddingGemma 2 returns ``{"embeddings_np": ...}`` from
        ``process_video_segment`` and one vector from ``embed_image``; the
        pplx page model returns one vector per band from ``embed_image``.
        """
        return self.segment_loader

    def _embed_segment_remotely(
        self,
        video_path,
        start_time: float,
        end_time: float,
        *,
        label: str,
        error_path,
        segment_id: str | None = None,
    ):
        """Embed one segment, raising when the service returns no vector.

        A missing vector must not fall through as ``None``: the caller stores
        what it gets, so an empty embedding is indexed as a document with no
        content instead of surfacing the failed call.
        """
        model_loader = self.profile_config.get("model_loader")
        result = self._segment_embedder.process_video_segment(
            video_path, start_time, end_time
        )
        embeddings = (
            result.get("embeddings_np", result.get("embeddings")) if result else None
        )
        if embeddings is None:
            self._raise_embedding_error(
                label,
                error_path,
                f"{model_loader} returned no embeddings",
                segment_id=segment_id,
            )
        self.logger.debug(
            f"    Generated {label.lower()} embeddings: "
            f"shape={getattr(embeddings, 'shape', 'unknown')}"
        )
        return embeddings

    def _should_load_model(self) -> bool:
        """Check if model should be loaded during initialization.

        ColPali/ColQwen models are loaded lazily when the first frame/chunk
        is processed. All other models (ColBERT, EmbeddingGemma 2) load at init.
        """
        model_loader = self.profile_config.get("model_loader")
        if not model_loader:
            raise ValueError(
                f"Profile config missing 'model_loader'. "
                f"Got keys: {sorted(self.profile_config.keys())}"
            )
        return model_loader not in ("colpali", "colqwen")

    def _load_model(self):
        """Load the embedding model based on model_loader configuration."""
        from cogniverse_core.common.models import get_or_load_model

        model_loader = self.profile_config.get("model_loader")
        if not model_loader:
            raise ValueError(
                f"Profile config missing 'model_loader'. "
                f"Got keys: {sorted(self.profile_config.keys())}"
            )

        try:
            if model_loader == "colbert":
                model_name = self.profile_config.get("semantic_model", self.model_name)
                self.colbert_model, _ = get_or_load_model(
                    model_name, self.profile_config, self.logger
                )
            elif model_loader in (OMNI_EMBED_LOADER, PPLX_PAGE_LOADER):
                self.segment_loader, _ = get_or_load_model(
                    self.profile_config.get("semantic_model", self.model_name),
                    self.profile_config,
                    self.logger,
                )
            elif model_loader == PPLX_EMBED_LOADER:
                self.text_embedder, _ = get_or_load_model(
                    self.model_name, self.profile_config, self.logger
                )
            elif model_loader in ("colpali", "colqwen"):
                self.model, self.processor = get_or_load_model(
                    self.model_name, self.profile_config, self.logger
                )
            else:
                raise ValueError(
                    f"Unknown model_loader={model_loader!r} in profile config."
                )
        except Exception as e:
            self.logger.error(f"Failed to load model: {e}")
            raise

    def generate_embeddings(
        self, video_data: dict[str, Any], output_dir: Path
    ) -> EmbeddingResult:
        """
        Generate embeddings using a unified approach for all segment types.

        The video_data should contain:
        - segments: List of segments to process (frames/chunks/windows)
        - segment_type: Type of segments (frame/chunk/window)
        - storage_mode: How to store (multi_doc/single_doc)
        - metadata: Additional metadata for documents
        """
        start_time = time.time()
        video_id = video_data.get("video_id", "unknown")

        # Extract segments - they could be under different keys
        segments = self._extract_segments(video_data)
        if not segments:
            return EmbeddingResult(
                video_id=video_id,
                total_documents=0,
                documents_processed=0,
                documents_fed=0,
                processing_time=time.time() - start_time,
                errors=[
                    failure_record(
                        video_id, "NoSegments", "No segments found in video_data"
                    )
                ],
                metadata={},
            )

        self.logger.info(
            f"📊 Processing {len(segments)} segments for {video_id} (schema: {self.schema_name})"
        )

        if "document_pages" in video_data:
            result = self._process_document_visual_segments(video_data, segments)
        elif "document_files" in video_data:
            result = self._process_document_segments(video_data, segments)
        elif "code_files" in video_data:
            result = self._process_code_segments(video_data, segments)
        elif "audio_files" in video_data:
            result = self._process_audio_segments(video_data, segments)
        else:
            storage_mode = video_data.get("storage_mode", self.storage_mode)

            if storage_mode == "single_doc":
                result = self._process_single_document(video_data, segments)
            else:
                result = self._process_multi_documents(video_data, segments)

        result.processing_time = time.time() - start_time
        self._release_video_capture()
        self.logger.info(
            f"Completed {video_id}: {result.documents_processed} processed, "
            f"{result.documents_fed} fed in {result.processing_time:.2f}s"
        )

        return result

    def _extract_segments(self, video_data: dict[str, Any]) -> list[dict[str, Any]]:
        """
        Extract segments from video_data, handling different key names.

        Segments could be under:
        - 'segments' (generic)
        - 'keyframes' (frame-based)
        - 'frames' (frame-based alternative)
        - 'chunks' (chunk-based)
        - 'video_chunks' (chunk-based alternative)
        - 'document_files' (document content)
        - 'code_files' (source-code chunks)
        - 'audio_files' (audio content)
        """
        for key in ["document_pages", "document_files", "code_files", "audio_files"]:
            if key in video_data:
                return video_data[key]

        # Try different keys in order of preference
        for key in ["segments", "keyframes", "frames", "chunks", "video_chunks"]:
            if key in video_data:
                segments = video_data[key]
                # Ensure it's a list
                if isinstance(segments, dict):
                    # Extract the actual segment list from dict structure
                    if "keyframes" in segments:
                        return segments["keyframes"]
                    elif "chunks" in segments:
                        return segments["chunks"]
                    elif "segments" in segments:
                        return segments["segments"]
                return segments if isinstance(segments, list) else []

        # Check for single_vector_processing structure
        if "single_vector_processing" in video_data:
            sv_data = video_data["single_vector_processing"]
            if "segments" in sv_data:
                return sv_data["segments"]

        return []

    @staticmethod
    def _frame_description_map(descriptions: Any) -> dict[str, str]:
        """Per-frame text map from the VLM wrapper
        ``{"video_id", "descriptions": {<frame_ref>: text}, ...}``, keyed by
        frame_number/frame_id."""
        if not isinstance(descriptions, dict):
            return {}
        inner = descriptions.get("descriptions")
        if isinstance(inner, dict):
            return inner
        return descriptions

    @staticmethod
    def _segment_transcript(
        segment: dict[str, Any], transcript_data: Any, whole_text: str
    ) -> str:
        """What a segment's document stores as its transcript: for a segment
        spanning a time range of a timed transcript, the text spoken in that
        range; otherwise the whole transcript."""
        if (
            "start_time" in segment
            and "end_time" in segment
            and isinstance(transcript_data, dict)
            and "segments" in transcript_data
        ):
            return spoken_between(
                transcript_data["segments"], segment["start_time"], segment["end_time"]
            )
        return whole_text

    @staticmethod
    def _segment_frame_ref(segment: dict[str, Any]) -> str | None:
        """The key a segment's description is stored under: a keyframe's frame
        reference, a chunk's segment id."""
        for key in ("frame_id", "frame_number", "segment_id"):
            if segment.get(key) is not None:
                return str(segment[key])
        return None

    @staticmethod
    def _resolve_title(original_filename: str | None, fallback: str) -> str:
        """Return the preserved upload basename or a clean fallback basename."""
        for candidate in (original_filename, fallback):
            if candidate is None:
                continue
            cleaned = str(candidate).strip()
            if cleaned:
                return Path(cleaned).name
        return ""

    @staticmethod
    def _remote_endpoint_label(processor: Any, fallback: str | None = None) -> str:
        """Label for the remote embedding endpoint; in-process processors have none."""
        endpoint = getattr(processor, "endpoint_url", None)
        if endpoint:
            return str(endpoint)
        if fallback:
            return fallback
        return "unknown endpoint"

    def _raise_embedding_error(
        self,
        source: str,
        source_path: Path,
        detail: str,
        *,
        endpoint: str | None = None,
        cause: Exception | None = None,
        segment_id: str | None = None,
    ) -> None:
        prefix = f"{source} embedding failed for {source_path}"
        if endpoint:
            prefix += f" via {endpoint}"
        context = {} if segment_id is None else {"segment_id": segment_id}
        error = EmbeddingGenerationError(f"{prefix}: {detail}", **context)
        if cause is not None:
            raise error from cause
        raise error

    def _embed_segment(self, segment_id: str, embed: Callable[[], Any]) -> Any:
        """``embed()``, attempted a second time when the first attempt fails
        transiently (``is_transient_failure``); a permanent failure, or a
        second failure, raises."""
        try:
            return embed()
        except Exception as first:
            if not is_transient_failure(first):
                raise
            self.logger.warning(
                f"Segment {segment_id} failed transiently, attempting it again: {first}"
            )
        return embed()

    def _process_multi_documents(
        self, video_data: dict[str, Any], segments: list[dict[str, Any]]
    ) -> EmbeddingResult:
        """Process segments as individual documents."""
        import gc

        video_id = video_data["video_id"]
        video_path = Path(video_data.get("video_path", ""))
        video_title = self._resolve_title(
            video_data.get("original_filename"), video_path.name or video_id
        )

        documents_processed = 0
        errors = SegmentFailures()
        feeds = FeedBatches(self._feed_documents, errors)

        # Get additional data
        transcript_data = video_data.get("transcript", {})
        frame_descriptions = self._frame_description_map(
            video_data.get("descriptions", {})
        )

        # Extract transcript text
        transcript_text = self._extract_transcript_text(transcript_data)

        for idx, segment, embeddings in self._iter_segment_embeddings(
            segments, video_path, video_data
        ):
            try:
                self.logger.debug(
                    f"  Processing segment {idx}/{len(segments)}: {segment.get('start_time', 0):.1f}s - {segment.get('end_time', 0):.1f}s"
                )
                if isinstance(embeddings, Exception):
                    raise embeddings

                # The generators return None only on failure — treating it as
                # a benign skip would silently index the video with fewer
                # documents than it has segments while reporting success.
                if embeddings is None:
                    raise ValueError(
                        "embedding generation returned no output (see error log)"
                    )
                self.logger.debug(
                    f"    ✅ Generated embeddings shape: {embeddings.shape}"
                )

                frame_ref = self._segment_frame_ref(segment)
                description = (
                    frame_descriptions.get(frame_ref, "")
                    if frame_ref is not None
                    else ""
                )

                # Create document for this segment
                doc = self._create_segment_document(
                    video_id=video_id,
                    segment=segment,
                    segment_idx=idx,
                    total_segments=len(segments),
                    embeddings=embeddings,
                    transcript=self._segment_transcript(
                        segment, transcript_data, transcript_text
                    ),
                    description=description,
                    source_url=video_data.get("source_url", ""),
                    title=video_title,
                )

                documents_processed += 1

                # Drop the per-segment embedding now — the document keeps the
                # copy it needs; ColPali multi-vector output is ~370 KB/frame.
                del embeddings

                if feeds.add(doc):
                    gc.collect()
                elif (idx + 1) % 20 == 0:
                    # Force a cycle collection so generational GC reclaims any
                    # PyTorch wrapper objects and the CPU allocator can return
                    # unused slabs.
                    gc.collect()

            except Exception as e:
                self.logger.error(f"Error processing segment {idx}: {e}")
                errors.add(self._segment_document_id(video_id, idx), e)

        feeds.flush()

        return EmbeddingResult(
            video_id=video_id,
            total_documents=len(segments),
            documents_processed=documents_processed,
            documents_fed=feeds.fed,
            processing_time=0,  # Set by caller
            errors=list(errors),
            transient=errors.transient,
            metadata={"num_segments": len(segments)},
        )

    def _process_single_document(
        self, video_data: dict[str, Any], segments: list[dict[str, Any]]
    ) -> EmbeddingResult:
        """Process all segments and create a single document."""
        video_id = video_data["video_id"]
        video_path = Path(video_data.get("video_path", ""))
        video_title = self._resolve_title(
            video_data.get("original_filename"), video_path.name or video_id
        )

        # Collect embeddings from all segments
        all_embeddings = []
        errors = SegmentFailures()

        for idx, segment, embeddings in self._iter_segment_embeddings(
            segments, video_path, video_data
        ):
            try:
                self.logger.debug(
                    f"  Processing segment {idx}/{len(segments)} for single doc"
                )
                if isinstance(embeddings, Exception):
                    raise embeddings
                if embeddings is None:
                    raise ValueError(
                        "embedding generation returned no output (see error log)"
                    )
                all_embeddings.append(embeddings)
                self.logger.debug(f"    ✅ Added embeddings shape: {embeddings.shape}")
            except Exception as e:
                self.logger.error(f"Error processing segment {idx}: {e}")
                errors.add(self._segment_document_id(video_id, idx), e)

        if not all_embeddings:
            return EmbeddingResult(
                video_id=video_id,
                total_documents=1,
                documents_processed=0,
                documents_fed=0,
                processing_time=0,
                errors=list(errors),
                transient=errors.transient,
                metadata={},
            )

        # Stack embeddings. vstack copies the inputs into a new contiguous
        # array, so the per-segment arrays are immediately redundant —
        # drop them to reclaim ~370 KB/frame × segment_count.
        combined_embeddings = (
            np.vstack(all_embeddings) if len(all_embeddings) > 1 else all_embeddings[0]
        )
        all_embeddings.clear()

        # Create single document
        doc = self._create_combined_document(
            video_id=video_id,
            embeddings=combined_embeddings,
            segments=segments,
            video_data=video_data,
            title=video_title,
        )

        documents_fed = 1 if self._feed_document(doc) else 0

        return EmbeddingResult(
            video_id=video_id,
            total_documents=1,
            documents_processed=1,
            documents_fed=documents_fed,
            processing_time=0,
            errors=list(errors),
            transient=errors.transient,
            metadata={"num_segments": len(segments)},
        )

    def _text_encoder(self):
        """The model that embeds document and code text: pplx-embed for a
        ``pplx_embed`` profile (8-bit vectors), EmbeddingGemma 2 for an
        ``embeddinggemma2`` one (one vector), else ColBERT (token vectors)."""
        if self.profile_config.get("model_loader") == OMNI_EMBED_LOADER:
            if self.segment_loader is None:
                self._load_model()
            return self.segment_loader
        if self.profile_config.get("model_loader") == PPLX_EMBED_LOADER:
            if self.text_embedder is None:
                self._load_model()
            return self.text_embedder
        if not self.colbert_model:
            self._load_model()
        if not self.colbert_model:
            raise RuntimeError(
                f"ColBERT model not loaded for text embedding. "
                f"Expected embedding_model containing 'colbert', got: {self.model_name!r}"
            )
        return self.colbert_model

    def _text_windows(
        self, text: str, context_at: Callable[[int], str] | None = None
    ) -> list[tuple[int, int]]:
        """Character spans of ``text`` the encoder represents in full.

        A text model embeds at most its document window — 300 tokens for
        LateOn, 2048 for LateOn-Code — and drops the rest without saying so,
        so a single encode of a whole file indexes only its opening. The
        served model returns the spans that tile the text; each span is
        indexed as its own document and the documents are aggregated per
        source at query time.

        With ``context_at``, a span is embedded behind the context line
        ``context_at(start)`` gives for its first character, so each span is
        the first window the model cuts from that line followed by the text
        ahead: the line and the span fit the window together. The text ahead
        is sent ``TEXT_WINDOW_LOOKAHEAD_CHARS`` at a time, and further when
        the model's window reaches past it.
        """
        windows = getattr(self._text_encoder(), "text_windows", None)
        if windows is None:
            raise RuntimeError(
                f"Text model {self.model_name!r} cannot report its document "
                "window, so long text would be silently truncated. Set "
                "inference_services.embedding on the profile so the model is "
                "served remotely."
            )
        if context_at is None:
            return windows([text])[0]

        spans = []
        lookahead = TEXT_WINDOW_LOOKAHEAD_CHARS
        start = 0
        while start < len(text):
            context = context_at(start)
            while True:
                stop = min(start + lookahead, len(text))
                cut = windows([context + text[start:stop]])[0]
                # The first window is the one the whole text would give once
                # a full window follows it or the text ends.
                if stop == len(text) or len(cut) > 2:
                    break
                lookahead *= 2
            end = start + cut[0][1] - len(context)
            if end <= start:
                raise ValueError(
                    f"The {len(context)}-character context line of the piece at "
                    f"character {start} leaves no room for text in the window "
                    f"of {self.model_name!r}."
                )
            spans.append((start, end))
            start = end
        return spans

    def _encode_windows(self, encoder, contexts: list[str], windows: list[str]):
        """Each window's vectors, embedded behind its context line: in the title
        of EmbeddingGemma 2's document prompt, ahead of the text for a model
        whose prompt has none."""
        if self.profile_config.get("model_loader") == OMNI_EMBED_LOADER:
            return encoder.encode(windows, is_query=False, titles=contexts)
        return encoder.encode(
            [context + window for context, window in zip(contexts, windows)],
            is_query=False,
        )

    def _process_document_segments(
        self, video_data: dict[str, Any], segments: list[dict[str, Any]]
    ) -> EmbeddingResult:
        """Process document files: encode each text window with the profile's
        text model, create Documents, feed to backend. ``metadata["windows"]``
        names each window's document and its character span of the file's
        extracted text."""
        content_id = video_data.get("video_id", "unknown")
        encoder = self._text_encoder()

        documents_processed = 0
        errors = SegmentFailures()
        feeds = FeedBatches(self._feed_documents, errors)
        fed_windows: list[dict[str, Any]] = []

        total_documents = 0

        for idx, doc_info in enumerate(segments):
            try:
                text = doc_info.get("extracted_text", "")
                if not text.strip():
                    raise ValueError(
                        f"Document {doc_info.get('filename', idx)!r} has no extracted text."
                    )

                title = self._resolve_title(
                    video_data.get("original_filename"),
                    doc_info.get("filename")
                    or Path(doc_info.get("path", "")).name
                    or doc_info.get("document_id", idx),
                )
                context_at = functools.partial(piece_context, doc_info, title)

                spans = self._text_windows(text, context_at)
                total_documents += len(spans)
                windows = [text[start:end] for start, end in spans]
                encoded = self._encode_windows(
                    encoder, [context_at(start) for start, _ in spans], windows
                )

                self.logger.info(
                    f"  📄 Document {doc_info.get('filename', idx)}: "
                    f"{len(windows)} window(s) over {len(text)} characters"
                )

                for window_index, ((start, end), window_embedding) in enumerate(
                    zip(spans, encoded)
                ):
                    page_number, headings = piece_position(doc_info, start)
                    embeddings_np = np.asarray(window_embedding)
                    if embeddings_np.dtype != np.int8:
                        embeddings_np = embeddings_np.astype(np.float32)
                    doc = Document(
                        id=(
                            f"{content_id}_{doc_info.get('document_id', idx)}"
                            f"_w{window_index:04d}"
                        ),
                        content_type=ContentType.DOCUMENT,
                        content_id=content_id,
                        status=ProcessingStatus.COMPLETED,
                    )
                    doc.add_embedding(
                        "embedding",
                        embeddings_np,
                        {"type": embeddings_np.dtype.name, "raw": True},
                    )
                    doc.add_metadata("document_id", doc_info.get("document_id", ""))
                    doc.add_metadata("document_title", title)
                    doc.add_metadata("document_type", doc_info.get("document_type", ""))
                    doc.add_metadata("document_path", doc_info.get("path", ""))
                    doc.add_metadata("full_text", windows[window_index])
                    doc.add_metadata(
                        "section_headings", SECTION_SEPARATOR.join(headings)
                    )
                    doc.add_metadata("page_number", page_number)
                    doc.add_metadata("page_count", doc_info.get("page_count", 1))
                    doc.add_metadata("chunk_index", window_index)
                    doc.add_metadata("chunk_count", len(spans))
                    doc.add_metadata("chunk_start", start)
                    doc.add_metadata("chunk_end", end)
                    if video_data.get("source_url"):
                        doc.add_metadata("source_url", video_data["source_url"])

                    documents_processed += 1
                    feeds.add(doc)
                    fed_windows.append(
                        fed_window(doc.id, doc_info.get("document_id", idx), start, end)
                    )

            except Exception as e:
                total_documents += 1
                self.logger.error(f"Error processing document {idx}: {e}")
                errors.add(f"{content_id}_{doc_info.get('document_id', idx)}", e)

        feeds.flush()

        return EmbeddingResult(
            video_id=content_id,
            total_documents=total_documents,
            documents_processed=documents_processed,
            documents_fed=feeds.fed,
            processing_time=0,
            errors=list(errors),
            transient=errors.transient,
            metadata={
                "num_documents": len(segments),
                "num_windows": total_documents,
                "windows": fed_windows,
                "window_unit": WINDOW_CHARACTERS,
            },
        )

    def _process_document_visual_segments(
        self, video_data: dict[str, Any], segments: list[dict[str, Any]]
    ) -> EmbeddingResult:
        """Embed each rendered PDF page with the profile's model and feed one
        Document per page.

        Each ``segment`` is a page from DocumentVisualSegmentationStrategy
        carrying ``path`` (page PNG) plus document_id/page_number/page_count/
        document_path/document_title, mapped onto the page schema's fields.
        ``_generate_frame_embeddings`` returns patch vectors for a ColPali
        profile, one vector for an EmbeddingGemma 2 profile and one vector
        per band for a pplx page profile.
        """
        content_id = video_data.get("video_id", "unknown")

        documents_processed = 0
        errors = SegmentFailures()
        feeds = FeedBatches(self._feed_documents, errors)

        for idx, page in enumerate(segments):
            try:
                page_path = Path(page.get("path", ""))
                if not page_path.exists():
                    raise ValueError(
                        f"Page image missing for "
                        f"{page.get('document_id', idx)!r}: {page_path}"
                    )

                embeddings_np = self._generate_frame_embeddings(page_path)
                if embeddings_np is None:
                    raise ValueError(f"Embedding failed for page {page_path.name}")
                embeddings_np = np.asarray(embeddings_np, dtype=np.float32)

                page_number = page.get("page_number", idx + 1)
                self.logger.info(
                    f"  🖼️ Page {page.get('document_id', idx)} p{page_number}: "
                    f"embeddings shape={embeddings_np.shape}"
                )

                doc = Document(
                    id=f"{content_id}_{page.get('document_id', idx)}_p{page_number}",
                    content_type=ContentType.DOCUMENT,
                    content_id=content_id,
                    status=ProcessingStatus.COMPLETED,
                )
                doc.add_embedding(
                    "embedding", embeddings_np, {"type": "float", "raw": True}
                )
                doc.add_metadata("document_id", page.get("document_id", ""))
                doc.add_metadata(
                    "document_title",
                    self._resolve_title(
                        video_data.get("original_filename"),
                        page.get("document_title")
                        or Path(page.get("document_path", "")).name
                        or page.get("document_id", idx),
                    ),
                )
                doc.add_metadata("document_type", page.get("document_type", "pdf"))
                doc.add_metadata("document_path", page.get("document_path", ""))
                doc.add_metadata("page_number", page_number)
                doc.add_metadata("page_count", page.get("page_count", len(segments)))
                if video_data.get("source_url"):
                    doc.add_metadata("source_url", video_data["source_url"])

                documents_processed += 1
                feeds.add(doc)

            except Exception as e:
                self.logger.error(f"Error processing page {idx}: {e}")
                errors.add(
                    f"{content_id}_{page.get('document_id', idx)}"
                    f"_p{page.get('page_number', idx + 1)}",
                    e,
                )

        feeds.flush()

        return EmbeddingResult(
            video_id=content_id,
            total_documents=len(segments),
            documents_processed=documents_processed,
            documents_fed=feeds.fed,
            processing_time=0,
            errors=list(errors),
            transient=errors.transient,
            metadata={"num_pages": len(segments)},
        )

    def _process_code_segments(
        self, video_data: dict[str, Any], segments: list[dict[str, Any]]
    ) -> EmbeddingResult:
        """Process source-code chunks: encode the chunk text with the profile's
        text model, build Documents whose metadata matches the code schema
        fields, feed to backend. EmbeddingGemma 2 embeds a chunk behind its file
        and chunk name.

        Each ``segment`` is an AST chunk from CodeSegmentationStrategy carrying
        ``extracted_text`` (the chunk source) plus ``chunk_name``/``chunk_type``/
        ``signature``/``line_start``/``line_end``/``language`` — mapped onto the
        ``code_*`` schema fields (code_id, file_path, chunk_name, chunk_type,
        language, signature, line_start, line_end, source_code). ``file_path``
        is the name the file was uploaded as, or the path it was read from
        when it was not uploaded.
        """
        content_id = video_data.get("video_id", "unknown")
        encoder = self._text_encoder()
        titled = self.profile_config.get("model_loader") == OMNI_EMBED_LOADER
        # An uploaded file is read from a cache copy named by its hash; its
        # chunks are filed under the name it was uploaded as.
        uploaded_as = self._resolve_title(video_data.get("original_filename"), "")

        documents_processed = 0
        errors = SegmentFailures()
        feeds = FeedBatches(self._feed_documents, errors)

        total_documents = 0

        for idx, seg in enumerate(segments):
            try:
                text = seg.get("extracted_text", "")
                if not text.strip():
                    raise ValueError(
                        f"Code chunk {seg.get('document_id', idx)!r} has no source text."
                    )

                spans = (
                    char_windows(text, OMNI_CODE_WINDOW_CHARS)
                    if titled
                    else self._text_windows(text)
                )
                total_documents += len(spans)
                windows = [text[start:end] for start, end in spans]
                if titled:
                    file_name = self._resolve_title(
                        video_data.get("original_filename"),
                        Path(seg.get("path", "")).name,
                    )
                    title = f"{file_name} {seg.get('chunk_name', '')}".strip()
                    encoded = encoder.encode(
                        windows, is_query=False, titles=[title] * len(windows)
                    )
                else:
                    encoded = encoder.encode(windows, is_query=False)

                self.logger.info(
                    f"  💻 Code chunk {seg.get('chunk_name', idx)}: "
                    f"{len(windows)} window(s) over {len(text)} characters"
                )

                for window_index, ((start, end), token_embeddings) in enumerate(
                    zip(spans, encoded)
                ):
                    embeddings_np = np.array(token_embeddings, dtype=np.float32)
                    doc = Document(
                        id=(
                            f"{content_id}_{seg.get('document_id', idx)}"
                            f"_w{window_index:04d}"
                        ),
                        content_type=ContentType.TEXT,
                        content_id=content_id,
                        status=ProcessingStatus.COMPLETED,
                    )
                    doc.add_embedding(
                        "embedding", embeddings_np, {"type": "float", "raw": True}
                    )
                    doc.add_metadata("code_id", seg.get("document_id", ""))
                    doc.add_metadata("file_path", uploaded_as or seg.get("path", ""))
                    doc.add_metadata("chunk_name", seg.get("chunk_name", ""))
                    doc.add_metadata("chunk_type", seg.get("chunk_type", ""))
                    doc.add_metadata("language", seg.get("language", ""))
                    doc.add_metadata("signature", seg.get("signature", ""))
                    doc.add_metadata("line_start", int(seg.get("line_start", 0)))
                    doc.add_metadata("line_end", int(seg.get("line_end", 0)))
                    doc.add_metadata("source_code", windows[window_index])
                    doc.add_metadata("chunk_index", window_index)
                    doc.add_metadata("chunk_count", len(spans))
                    doc.add_metadata("chunk_start", start)
                    doc.add_metadata("chunk_end", end)

                    documents_processed += 1
                    feeds.add(doc)

            except Exception as e:
                total_documents += 1
                self.logger.error(f"Error processing code chunk {idx}: {e}")
                errors.add(f"{content_id}_{seg.get('document_id', idx)}", e)

        feeds.flush()

        return EmbeddingResult(
            video_id=content_id,
            total_documents=total_documents,
            documents_processed=documents_processed,
            documents_fed=feeds.fed,
            processing_time=0,
            errors=list(errors),
            transient=errors.transient,
            metadata={"num_documents": len(segments), "num_windows": total_documents},
        )

    def _acoustic_embedding(
        self,
        audio_generator: Any,
        audio_path: Path,
        *,
        required: bool,
        label: str,
    ) -> Any:
        """The clip's CLAP vector, or ``None`` where nothing serves one.

        A profile that binds the acoustic-embedding service carries that
        vector as part of every audio document, so a service that errors
        fails the run instead of indexing the clip without it. With no
        service bound the vector would come from an in-process model the
        deployed image does not ship, and the semantic document stands on
        its own.
        """
        if required:
            return audio_generator.generate_acoustic_embedding(audio_path=audio_path)
        try:
            return audio_generator.generate_acoustic_embedding(audio_path=audio_path)
        except Exception as exc:
            self.logger.warning(
                f"Acoustic embedding unavailable for {label}: {exc} — feeding "
                f"semantic-only audio chunk"
            )
            return None

    def _process_audio_segments(
        self, video_data: dict[str, Any], segments: list[dict[str, Any]]
    ) -> EmbeddingResult:
        """Process audio files: CLAP acoustic embeddings, and the transcript's in
        the profile's text model. A profile whose EmbeddingGemma 2 hears the
        audio itself goes through ``_process_omni_audio_segments``."""
        omni = self.profile_config.get("model_loader") == OMNI_EMBED_LOADER
        if omni and "audio" in (self.profile_config.get("modalities") or []):
            return self._process_omni_audio_segments(video_data, segments)

        from cogniverse_core.common.models.audio_embedding_generator import (
            AudioEmbeddingGenerator,
        )

        content_id = video_data.get("video_id", "unknown")

        encoder = self._text_encoder()

        clap_model_name = self.profile_config.get(
            "embedding_model", "laion/clap-htsat-unfused"
        )
        clap_endpoint_url = self.profile_config.get("acoustic_endpoint_url")
        audio_generator = AudioEmbeddingGenerator(
            clap_model=clap_model_name,
            clap_endpoint_url=clap_endpoint_url,
        )

        transcript_data = video_data.get("transcript", {})
        if not isinstance(transcript_data, dict):
            raise TypeError(
                f"Expected transcript_data to be a dict, got {type(transcript_data).__name__!r}."
            )
        transcript_text = transcript_data.get("full_text", "")

        documents_processed = 0
        total_documents = 0
        errors = SegmentFailures()
        feeds = FeedBatches(self._feed_documents, errors)
        fed_windows: list[dict[str, Any]] = []

        for idx, audio_info in enumerate(segments):
            try:
                audio_path = Path(audio_info["path"])
                title = self._resolve_title(
                    video_data.get("original_filename"),
                    audio_info.get("filename")
                    or audio_path.name
                    or audio_info.get("audio_id", idx),
                )

                acoustic_emb = self._acoustic_embedding(
                    audio_generator,
                    audio_path,
                    required=bool(clap_endpoint_url),
                    label=str(audio_info.get("filename", idx)),
                )

                if transcript_text.strip():
                    spans = self._text_windows(transcript_text)
                    windows = [transcript_text[start:end] for start, end in spans]
                    encoded = (
                        encoder.encode(
                            windows, is_query=False, titles=[title] * len(windows)
                        )
                        if omni
                        else encoder.encode(windows, is_query=False)
                    )
                elif acoustic_emb is not None:
                    # No speech: the clip is indexed by its sound alone.
                    spans, windows, encoded = [(0, 0)], [""], [None]
                else:
                    raise ValueError(
                        f"Audio file {audio_path.name!r} has no transcript text "
                        "and no acoustic embedding: nothing to index it by."
                    )
                total_documents += len(spans)

                acoustic_shape = None if acoustic_emb is None else acoustic_emb.shape
                self.logger.info(
                    f"  🔊 Audio {audio_info.get('filename', idx)}: "
                    f"acoustic={acoustic_shape}, "
                    f"{len(windows)} transcript window(s)"
                )

                for window_index, ((start, end), semantic) in enumerate(
                    zip(spans, encoded)
                ):
                    # Create Document with dual embeddings
                    doc = Document(
                        id=(
                            f"{content_id}_{audio_info.get('audio_id', idx)}"
                            f"_w{window_index:04d}"
                        ),
                        content_type=ContentType.AUDIO,
                        content_id=content_id,
                        status=ProcessingStatus.COMPLETED,
                    )

                    # A single vector is stored as a pre-formatted Vespa field in
                    # metadata: the ingestion client maps a metadata key that names
                    # a schema field onto it. The acoustic embedding describes the
                    # whole clip, so every transcript window of that clip carries it.
                    if semantic is not None and omni:
                        doc.add_metadata("semantic_embedding", semantic.tolist())
                    elif semantic is not None:
                        doc.add_embedding(
                            "embedding",
                            np.array(semantic, dtype=np.float32),
                            {"type": "float", "raw": True},
                        )
                    if acoustic_emb is not None:
                        doc.add_metadata("acoustic_embedding", acoustic_emb.tolist())

                    doc.add_metadata(
                        "audio_id", audio_info.get("audio_id", audio_path.stem)
                    )
                    doc.add_metadata("audio_title", title)
                    doc.add_metadata("audio_path", str(audio_path))
                    doc.add_metadata("audio_transcript", windows[window_index])
                    doc.add_metadata("chunk_index", window_index)
                    doc.add_metadata("chunk_count", len(spans))
                    doc.add_metadata("chunk_start", start)
                    doc.add_metadata("chunk_end", end)
                    language = transcript_data.get("language")
                    if language:
                        doc.add_metadata("audio_language", str(language))
                    duration = transcript_data.get("duration")
                    if duration is not None:
                        doc.add_metadata("audio_duration", float(duration))
                    if video_data.get("source_url"):
                        doc.add_metadata("source_url", video_data["source_url"])

                    documents_processed += 1
                    feeds.add(doc)
                    fed_windows.append(
                        fed_window(doc.id, audio_info.get("audio_id", idx), start, end)
                    )

            except Exception as e:
                total_documents += 1
                self.logger.error(f"Error processing audio {idx}: {e}")
                errors.add(f"{content_id}_{audio_info.get('audio_id', idx)}", e)

        feeds.flush()

        return EmbeddingResult(
            video_id=content_id,
            total_documents=total_documents,
            documents_processed=documents_processed,
            documents_fed=feeds.fed,
            processing_time=0,
            errors=list(errors),
            transient=errors.transient,
            metadata={
                "num_audio_files": len(segments),
                "num_windows": total_documents,
                "windows": fed_windows,
                "window_unit": WINDOW_CHARACTERS,
            },
        )

    def _process_omni_audio_segments(
        self, video_data: dict[str, Any], segments: list[dict[str, Any]]
    ) -> EmbeddingResult:
        """One EmbeddingGemma 2 document per audio window of at most 10 s.

        A window whose embedding fails, after a second attempt when the
        failure is transient, is recorded under its document id; the file's
        other windows still feed.
        """
        from cogniverse_core.common.models.model_loaders import (
            audio_windows,
            media_duration_seconds,
        )

        content_id = video_data.get("video_id", "unknown")
        if self.segment_loader is None:
            self._load_model()
        transcript_data = video_data.get("transcript") or {}
        spoken = transcript_data.get("segments") or []

        errors = SegmentFailures()
        feeds = FeedBatches(self._feed_documents, errors)
        total_documents = 0
        documents_processed = 0
        fed_windows: list[dict[str, Any]] = []
        for idx, audio_info in enumerate(segments):
            try:
                audio_path = Path(audio_info["path"])
                duration = transcript_data.get("duration") or media_duration_seconds(
                    audio_path
                )
                windows = audio_windows(float(duration))
                audio_id = audio_info.get("audio_id", audio_path.stem)
                title = self._resolve_title(
                    video_data.get("original_filename"),
                    audio_info.get("filename") or audio_path.name or audio_id,
                )
                total_documents += len(windows)
                for window_index, (start, end) in enumerate(windows):
                    window_id = f"{content_id}_{audio_id}_w{window_index:04d}"
                    try:
                        vector = self._embed_segment(
                            window_id,
                            functools.partial(
                                self.segment_loader.embed_audio_window,
                                audio_path,
                                start,
                                end,
                            ),
                        )
                    except Exception as e:
                        self.logger.error(f"Error embedding audio {window_id}: {e}")
                        errors.add(window_id, e)
                        continue
                    doc = Document(
                        id=window_id,
                        content_type=ContentType.AUDIO,
                        content_id=content_id,
                        status=ProcessingStatus.COMPLETED,
                    )
                    doc.add_embedding(
                        "embedding", vector, {"type": "float", "raw": True}
                    )
                    doc.add_metadata("audio_id", audio_id)
                    doc.add_metadata("audio_title", title)
                    doc.add_metadata("audio_path", str(audio_path))
                    doc.add_metadata(
                        "audio_transcript",
                        " ".join(
                            segment["text"]
                            for segment in spoken
                            if segment["start"] < end and segment["end"] > start
                        ),
                    )
                    doc.add_metadata("chunk_index", window_index)
                    doc.add_metadata("chunk_count", len(windows))
                    doc.add_metadata("chunk_start", start)
                    doc.add_metadata("chunk_end", end)
                    doc.add_metadata("audio_duration", float(duration))
                    language = transcript_data.get("language")
                    if language:
                        doc.add_metadata("audio_language", str(language))
                    if video_data.get("source_url"):
                        doc.add_metadata("source_url", video_data["source_url"])
                    feeds.add(doc)
                    documents_processed += 1
                    fed_windows.append(fed_window(window_id, audio_id, start, end))
            except Exception as e:
                total_documents += 1
                self.logger.error(f"Error processing audio {idx}: {e}")
                errors.add(f"{content_id}_{audio_info.get('audio_id', idx)}", e)

        feeds.flush()
        return EmbeddingResult(
            video_id=content_id,
            total_documents=total_documents,
            documents_processed=documents_processed,
            documents_fed=feeds.fed,
            processing_time=0,
            errors=list(errors),
            transient=errors.transient,
            metadata={
                "num_audio_files": len(segments),
                "num_windows": total_documents,
                "windows": fed_windows,
                "window_unit": WINDOW_SECONDS,
            },
        )

    def _generate_segment_embeddings(
        self,
        segment: dict[str, Any],
        video_path: Path,
        video_data: dict[str, Any],
        segment_id: str,
    ) -> np.ndarray:
        """
        Generate embeddings for a single segment.

        Handles different segment types:
        - Frame: Load image and process
        - Chunk: Process video file or segment
        - Window: Process time range

        Raises:
            EmbeddingGenerationError: the segment's embedding failed.
            ValueError: the segment carries no path and no time range.
        """
        # All segments are now dictionaries
        # Check for chunk segments first (video files)
        if "chunk_path" in segment:
            # Pre-extracted chunk
            chunk_path = Path(segment["chunk_path"])
            return self._generate_chunk_embeddings(chunk_path)
        elif "path" in segment:
            # Check if path points to video chunk or image frame
            path = Path(segment["path"])
            if path.suffix.lower() in [".mp4", ".avi", ".mov", ".mkv"]:
                # Video chunk
                return self._generate_chunk_embeddings(path)
            else:
                # Image frame
                return self._generate_frame_embeddings(path)
        elif "frame_path" in segment:
            # Frame segment
            frame_path = Path(segment["frame_path"])
            return self._generate_frame_embeddings(frame_path)
        elif "start_time" in segment and "end_time" in segment:
            # Time-based segment (including single-vector segments)
            return self._generate_time_segment_embeddings(
                video_path,
                segment["start_time"],
                segment["end_time"],
                segment_id=segment_id,
            )
        else:
            raise ValueError(
                f"Segment {segment_id} has no path and no time range: "
                f"keys {sorted(segment)}"
            )

    # Frames grouped per remote embedding call; their per-image requests run
    # concurrently and vLLM's continuous batching shares the forward passes.
    _REMOTE_FRAME_BATCH = 8

    def _generate_frame_embeddings_batch(
        self, frame_paths: list[Path]
    ) -> list[np.ndarray]:
        """Encode several frames through the remote client in one call.

        Returns one pooled [T, D] float32 array per input frame, in input order.
        """
        images = []
        for path in frame_paths:
            try:
                with Image.open(path) as image:
                    images.append(image.convert("RGB"))
            except Exception as e:
                self.logger.error(f"Error loading frame {path}: {e}")
                self._raise_embedding_error("Frame", path, str(e), cause=e)

        endpoint = self._remote_endpoint_label(self.processor)
        try:
            result = self.processor.process_images(images, model_name=self.model_name)
        except Exception as e:
            self._raise_embedding_error(
                "Frame",
                frame_paths[0],
                f"{type(e).__name__}: {e}",
                endpoint=endpoint,
                cause=e,
            )
        images.clear()

        if not isinstance(result, dict):
            self._raise_embedding_error(
                "Frame",
                frame_paths[0],
                f"unexpected response type {type(result).__name__}",
                endpoint=endpoint,
            )

        raw = result.get("embeddings", [])
        # One image returns a single [T, D] array; several return an object
        # array with one [T, D] row per image.
        rows = (
            [np.asarray(raw)] if len(frame_paths) == 1 else [np.asarray(r) for r in raw]
        )
        if len(rows) != len(frame_paths):
            self._raise_embedding_error(
                "Frame",
                frame_paths[0],
                f"unexpected shape {np.asarray(raw).shape}",
                endpoint=endpoint,
            )

        out: list[np.ndarray] = []
        for path, arr in zip(frame_paths, rows):
            if arr.ndim == 0 or arr.size == 0:
                self._raise_embedding_error(
                    "Frame",
                    path,
                    f"unexpected shape {arr.shape}",
                    endpoint=endpoint,
                )
            # Server may return one multi-vector per image as [1, T, D];
            # unwrap to [T, D] to match the local path.
            if arr.ndim == 3 and arr.shape[0] == 1:
                arr = arr[0]
            if arr.ndim != 2:
                self._raise_embedding_error(
                    "Frame",
                    path,
                    f"unexpected shape {arr.shape}",
                    endpoint=endpoint,
                )
            arr = pool_document_tokens(arr, self._token_pool_factor)
            out.append(arr.astype(np.float32, copy=False))
        self.logger.info(
            f"    🖼️ Generated embeddings for {len(frame_paths)} frame(s) (remote)"
        )
        return out

    def _iter_segment_embeddings(self, segments, video_path, video_data):
        """Yield ``(idx, segment, embeddings)`` in segment order.

        Consecutive frame segments served by a remote inference client are
        encoded in batches of ``_REMOTE_FRAME_BATCH`` so their requests run
        concurrently; a failed batch is followed by one call per frame. Every
        other segment goes through ``_embed_segment``. Failures are yielded as
        the exception instance so the consuming loop records them.
        """
        from cogniverse_core.common.models.model_loaders import (
            RemoteInferenceClient,
        )

        i, n = 0, len(segments)
        while i < n:
            segment = segments[i]
            if "frame_path" in segment:
                if not self.model:
                    with self._model_load_lock:
                        if not self.model:
                            self._load_model()
                if isinstance(self.processor, RemoteInferenceClient):
                    batch = []
                    while (
                        i + len(batch) < n
                        and len(batch) < self._REMOTE_FRAME_BATCH
                        and "frame_path" in segments[i + len(batch)]
                    ):
                        batch.append(segments[i + len(batch)])
                    try:
                        embs: list = self._generate_frame_embeddings_batch(
                            [Path(s["frame_path"]) for s in batch]
                        )
                    except Exception:
                        # Batch failed as a unit — retry frames one at a time
                        # so a single bad frame doesn't take out neighbours.
                        embs = []
                        for s in batch:
                            try:
                                embs.append(
                                    self._generate_frame_embeddings(
                                        Path(s["frame_path"])
                                    )
                                )
                            except Exception as exc:
                                embs.append(exc)
                    for offset, (s, emb) in enumerate(zip(batch, embs)):
                        yield i + offset, s, emb
                    i += len(batch)
                    continue
            segment_id = self._segment_document_id(video_data["video_id"], i)
            try:
                emb = self._embed_segment(
                    segment_id,
                    functools.partial(
                        self._generate_segment_embeddings,
                        segment,
                        video_path,
                        video_data,
                        segment_id,
                    ),
                )
            except Exception as exc:
                emb = exc
            yield i, segment, emb
            i += 1

    def _generate_frame_embeddings(self, frame_path: Path) -> np.ndarray | None:
        """Generate embeddings for a single frame."""
        if self._segment_embedder is not None:
            try:
                return self._segment_embedder.embed_image(frame_path)
            except Exception as e:
                self._raise_embedding_error("Frame", frame_path, str(e), cause=e)

        if not self.model:
            with self._model_load_lock:
                if not self.model:
                    self._load_model()

        if not self.model or not self.processor:
            self.logger.error("Model or processor not loaded")
            self._raise_embedding_error(
                "Frame", frame_path, "model or processor not loaded"
            )

        try:
            # Remote ColPali path: RemoteColPaliLoader returns the same
            # RemoteInferenceClient as both ``model`` and ``processor``.
            # ``process_images`` ships base64 PNGs to the remote pod and
            # returns a dict of {"embeddings": np.ndarray}. The local
            # PyTorch path below would crash on it (``dict`` has no
            # ``.to()`` and the client has no ``.device``).
            from cogniverse_core.common.models.model_loaders import (
                RemoteInferenceClient,
            )

            if isinstance(self.processor, RemoteInferenceClient):
                return self._generate_frame_embeddings_batch([frame_path])[0]

            # Context manager releases the decoded PIL buffer (~6 MB at 1080p)
            # as soon as process_images copies pixel_values into a tensor.
            # Without this, the PIL Image refcount keeps the decoded RGB bytes
            # alive for the full segment loop and bloats the process by
            # 6 MB × N_frames over an ingestion run.
            import torch

            with Image.open(frame_path) as image:
                image = image.convert("RGB")
                batch_inputs = self.processor.process_images([image]).to(
                    self.model.device
                )

            with torch.no_grad():
                embeddings = self.model(**batch_inputs)

            embeddings_np = embeddings.cpu().to(torch.float32).numpy()

            # Drop the processor/model intermediate tensors before the next
            # frame's forward pass so PyTorch's CPU caching allocator can
            # reuse the slab. Without this the allocator holds per-frame
            # activations (hundreds of MB for ColPali-family models) across
            # the whole segment loop, accumulating into GB-scale bloat.
            del batch_inputs, embeddings

            self.logger.info(
                f"    🖼️ Generated embeddings for frame {frame_path.name}: shape={embeddings_np.shape}"
            )
            return embeddings_np

        except EmbeddingGenerationError:
            raise
        except Exception as e:
            self.logger.error(f"Error generating frame embeddings: {e}")
            self._raise_embedding_error("Frame", frame_path, str(e), cause=e)

    def _generate_chunk_embeddings(self, chunk_path: Path) -> np.ndarray | None:
        """Generate embeddings for a video chunk."""
        import cv2

        cap = cv2.VideoCapture(str(chunk_path))
        frames = []
        try:
            model_loader = self.profile_config.get("model_loader")
            if model_loader in ("colpali", "colqwen"):
                # ColPali/ColQwen load lazily on first use — the chunk path is a
                # first-use site, same as the frame path.
                if not self.model:
                    with self._model_load_lock:
                        if not self.model:
                            self._load_model()
                if not self.model or not self.processor:
                    self.logger.error("Model or processor not loaded")
                    self._raise_embedding_error(
                        "Chunk", chunk_path, "model or processor not loaded"
                    )

                # ColQwen/video-chunk model processes video chunks
                fps = cap.get(cv2.CAP_PROP_FPS)
                total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                target_fps = self.profile_config.get("fps", 0.5)

                # Calculate frame indices to extract
                interval = int(fps / target_fps) if fps > target_fps else 1
                frame_indices = list(range(0, total_frames, interval))[:10]

                for idx in frame_indices:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                    ret, frame = cap.read()
                    if ret:
                        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                        pil_image = Image.fromarray(frame_rgb)
                        frames.append(pil_image)

                if not frames:
                    self.logger.error(
                        f"No frames extracted from chunk {chunk_path} "
                        f"(frame_count={len(frames)})"
                    )
                    self._raise_embedding_error(
                        "Chunk",
                        chunk_path,
                        f"no readable frames extracted (frame_count={len(frames)})",
                    )

                # Remote ColPali/ColQwen path — see _generate_frame_embeddings
                # for the rationale (RemoteInferenceClient.process_images
                # returns a dict, not a tensor container).
                from cogniverse_core.common.models.model_loaders import (
                    RemoteInferenceClient,
                )

                if isinstance(self.processor, RemoteInferenceClient):
                    n_frames = len(frames)
                    endpoint = self._remote_endpoint_label(self.processor)
                    try:
                        result = self.processor.process_images(
                            frames, model_name=self.model_name, retried=False
                        )
                    except Exception as e:
                        self._raise_embedding_error(
                            "Chunk",
                            chunk_path,
                            f"{type(e).__name__}: {e}",
                            endpoint=endpoint,
                            cause=e,
                        )
                    finally:
                        frames.clear()

                    if not isinstance(result, dict):
                        self._raise_embedding_error(
                            "Chunk",
                            chunk_path,
                            f"unexpected response type {type(result).__name__}",
                            endpoint=endpoint,
                        )

                    embeddings_arr = np.asarray(result.get("embeddings", []))
                    if (
                        n_frames == 1
                        and embeddings_arr.ndim == 3
                        and embeddings_arr.shape[0] == 1
                    ):
                        embeddings_arr = embeddings_arr[0]
                    if (
                        embeddings_arr.size == 0
                        or embeddings_arr.ndim < 2
                        or embeddings_arr.ndim > 3
                    ):
                        self._raise_embedding_error(
                            "Chunk",
                            chunk_path,
                            f"unexpected shape {embeddings_arr.shape}",
                            endpoint=endpoint,
                        )
                    # Remote returns shape [N_frames, T, D]; mean-pool over the
                    # frame dim ONLY when there is more than one frame. For a
                    # single frame the array is already (T, D) — mean-pooling it
                    # would collapse the token dim to (D,), which the multi-vector
                    # chunk schema rejects.
                    chunk_arr = (
                        embeddings_arr.mean(axis=0, dtype=np.float64)
                        if n_frames > 1
                        else embeddings_arr
                    )
                    if chunk_arr.ndim == 2 and chunk_arr.shape[0] > 1:
                        chunk_arr = pool_document_tokens(
                            chunk_arr, self._token_pool_factor
                        )
                    return chunk_arr.astype(np.float32, copy=False)

                import torch

                batch_inputs = self.processor.process_images(frames).to(
                    self.model.device
                )
                # Release decoded RGB buffers (up to 10 × ~6 MB) now that
                # process_images has copied them into pixel_values tensors.
                frames.clear()

                with torch.no_grad():
                    embeddings = self.model(**batch_inputs)

                embeddings_np = embeddings.cpu().numpy()
                result = embeddings_np.mean(axis=0)
                if result.ndim == 2 and result.shape[0] > 1:
                    result = pool_document_tokens(result, self._token_pool_factor)

                # Drop tensors so the CPU allocator can reclaim activations
                # before the caller moves on to the next chunk.
                del batch_inputs, embeddings, embeddings_np
                return result

            elif self._segment_embedder is not None:
                import subprocess

                cmd = [
                    "ffprobe",
                    "-v",
                    "error",
                    "-show_entries",
                    "format=duration",
                    "-of",
                    "default=noprint_wrappers=1:nokey=1",
                    str(chunk_path),
                ]
                probe = subprocess.run(cmd, capture_output=True, text=True)
                duration = (
                    float(probe.stdout.strip()) if probe.returncode == 0 else 30.0
                )

                return self._embed_segment_remotely(
                    chunk_path, 0, duration, label="Chunk", error_path=chunk_path
                )

            else:
                import torch

                if hasattr(self.processor, "process_videos"):
                    batch_inputs = self.processor.process_videos([str(chunk_path)]).to(
                        self.model.device
                    )
                else:
                    batch_inputs = self.processor.process_images([str(chunk_path)]).to(
                        self.model.device
                    )

                with torch.no_grad():
                    embeddings = self.model(**batch_inputs)

                return embeddings.cpu().numpy()

        except EmbeddingGenerationError:
            raise
        except Exception as e:
            self.logger.error(f"Error generating chunk embeddings: {e}")
            self._raise_embedding_error("Chunk", chunk_path, str(e), cause=e)
        finally:
            try:
                cap.release()
            except Exception:
                pass

    def _get_video_capture(self, video_path: Path):
        """Reuse one cv2.VideoCapture across the segments of a video —
        reopening the file per time segment paid container parsing and seek
        table setup N times per ingest. Released by ``generate_embeddings``."""
        import cv2

        cached = getattr(self._tls, "segment_capture", None)
        if cached is not None and cached[0] == str(video_path) and cached[1].isOpened():
            return cached[1]
        self._release_video_capture()
        cap = cv2.VideoCapture(str(video_path))
        self._tls.segment_capture = (str(video_path), cap)
        return cap

    def _release_video_capture(self) -> None:
        cached = getattr(self._tls, "segment_capture", None)
        if cached is not None:
            try:
                cached[1].release()
            except Exception:
                pass
        self._tls.segment_capture = None

    def _generate_time_segment_embeddings(
        self,
        video_path: Path,
        start_time: float,
        end_time: float,
        *,
        segment_id: str,
    ) -> np.ndarray:
        """Generate embeddings for a time segment.

        Raises:
            EmbeddingGenerationError: carrying ``segment_id``, when the segment
                yields no frames or the embedding call fails.
        """
        label = "Time segment"
        try:
            if self._segment_embedder is not None:
                self.logger.debug(
                    f"    Time segment: start={start_time:.1f}s, end={end_time:.1f}s"
                )
                return self._embed_segment_remotely(
                    video_path,
                    start_time,
                    end_time,
                    label=label,
                    error_path=video_path,
                    segment_id=segment_id,
                )
            # Extract frames from time segment for other models
            import cv2

            # ColPali/ColQwen load lazily on first use; this frame-extraction
            # path uses self.model/self.processor, so load them if needed.
            if (
                self.profile_config.get("model_loader") in ("colpali", "colqwen")
                and not self.model
            ):
                with self._model_load_lock:
                    if not self.model:
                        self._load_model()

            cap = self._get_video_capture(video_path)
            fps = cap.get(cv2.CAP_PROP_FPS)

            # Set to start time
            start_frame = int(start_time * fps)
            end_frame = int(end_time * fps)
            cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

            frames = []
            target_fps = self.profile_config.get("fps", 0.5)
            interval = int(fps / target_fps) if fps > target_fps else 1

            for frame_idx in range(
                start_frame, min(end_frame, start_frame + 10 * interval), interval
            ):
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
                ret, frame = cap.read()
                if ret:
                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    frames.append(Image.fromarray(frame_rgb))

            if not frames:
                self._raise_embedding_error(
                    label,
                    video_path,
                    f"no readable frames between {start_time:.1f}s and {end_time:.1f}s",
                    segment_id=segment_id,
                )

            # Remote ColPali/ColQwen path — same dict-vs-tensor split as
            # _generate_frame_embeddings.
            from cogniverse_core.common.models.model_loaders import (
                RemoteInferenceClient,
            )

            if isinstance(self.processor, RemoteInferenceClient):
                endpoint = self._remote_endpoint_label(self.processor)
                result = self.processor.process_images(
                    frames, model_name=self.model_name, retried=False
                )
                embeddings_arr = np.asarray(result.get("embeddings", []))
                if embeddings_arr.size == 0:
                    self._raise_embedding_error(
                        label,
                        video_path,
                        f"no embeddings returned for {len(frames)} frame(s)",
                        endpoint=endpoint,
                        segment_id=segment_id,
                    )
                if len(frames) > 1 and embeddings_arr.ndim >= 2:
                    embeddings_arr = embeddings_arr.mean(axis=0, dtype=np.float64)
                if embeddings_arr.ndim == 2 and embeddings_arr.shape[0] > 1:
                    embeddings_arr = pool_document_tokens(
                        embeddings_arr, self._token_pool_factor
                    )
                return embeddings_arr.astype(np.float32, copy=False)

            import torch

            batch_inputs = self.processor.process_images(frames).to(self.model.device)
            with torch.no_grad():
                embeddings = self.model(**batch_inputs)

            embeddings_np = embeddings.cpu().numpy()
            seg_arr = embeddings_np.mean(axis=0) if len(frames) > 1 else embeddings_np
            if seg_arr.ndim == 2 and seg_arr.shape[0] > 1:
                seg_arr = pool_document_tokens(seg_arr, self._token_pool_factor)
            return seg_arr

        except EmbeddingGenerationError:
            raise
        except Exception as e:
            self.logger.error(f"Error generating time segment embeddings: {e}")
            self._raise_embedding_error(
                label,
                video_path,
                f"{type(e).__name__}: {e}",
                cause=e,
                segment_id=segment_id,
            )

    @staticmethod
    def _segment_document_id(video_id: str, segment_idx: int) -> str:
        """The id of the document a video segment is indexed as."""
        return f"{video_id}_seg_{segment_idx}"

    def _create_segment_document(
        self,
        video_id: str,
        segment: dict[str, Any],
        segment_idx: int,
        total_segments: int,
        embeddings: np.ndarray,
        transcript: str = "",
        description: str = "",
        source_url: str = "",
        title: str = "",
    ) -> Document:
        """Create a Document for a single segment."""
        # All segments use generic Document now - no MediaType needed
        # Extract timing info
        start_time = segment.get("timestamp", segment.get("start_time", 0.0))
        end_time = segment.get("end_time", start_time + 1.0)

        doc_id = self._segment_document_id(video_id, segment_idx)

        document = Document(
            id=doc_id,
            content_type=ContentType.VIDEO,
            content_id=video_id,
            status=ProcessingStatus.COMPLETED,
        )

        # Add embeddings
        document.add_embedding("embedding", embeddings, {"type": "float", "raw": True})

        # Add temporal metadata
        document.add_metadata("start_time", start_time)
        document.add_metadata("end_time", end_time)
        document.add_metadata("segment_index", segment_idx)
        document.add_metadata("total_segments", total_segments)

        # Add transcript if available
        if transcript:
            document.add_metadata("audio_transcript", transcript)

        # Add basic metadata
        document.add_metadata("video_id", video_id)
        document.add_metadata("video_title", self._resolve_title(title, video_id))

        # Canonical source URI — declared in the schema; consumers resolve bytes
        # (visual evaluators / frame extraction) from it.
        if source_url:
            document.add_metadata("source_url", source_url)

        # Add description if available
        if description:
            document.add_metadata("description", description)

        return document

    def _create_combined_document(
        self,
        video_id: str,
        embeddings: np.ndarray,
        segments: list[dict[str, Any]],
        video_data: dict[str, Any],
        title: str = "",
    ) -> Document:
        """Create a single Document containing all segments."""
        # Extract timing info from segments (all are dicts now)
        start_times = [s.get("start_time", 0.0) for s in segments]
        end_times = [s.get("end_time", 0.0) for s in segments]

        # Get transcript
        transcript = self._extract_transcript_text(video_data.get("transcript", {}))

        document = Document(
            id=video_id,
            content_type=ContentType.VIDEO,
            content_id=video_id,
            status=ProcessingStatus.COMPLETED,
        )

        # Add embeddings
        document.add_embedding(
            "embedding",
            embeddings,
            {"type": "float", "raw": True, "storage_mode": "combined"},
        )

        # Add temporal metadata
        if start_times and end_times:
            document.add_metadata("start_time", min(start_times))
            document.add_metadata("end_time", max(end_times))

        document.add_metadata("total_segments", len(segments))

        # Add transcript if available
        if transcript:
            document.add_metadata("audio_transcript", transcript)

        # Add basic metadata
        document.add_metadata("video_id", video_id)
        document.add_metadata("video_title", self._resolve_title(title, video_id))

        # Canonical source URI — declared in the schema; consumers resolve bytes
        # (visual evaluators / frame extraction) from it.
        source_url = video_data.get("source_url", "")
        if source_url:
            document.add_metadata("source_url", source_url)

        return document

    def _extract_transcript_text(self, transcript_data: Any) -> str:
        """Extract text from various transcript formats."""
        if not transcript_data:
            return ""

        if isinstance(transcript_data, str):
            return transcript_data
        elif isinstance(transcript_data, list):
            return " ".join([s.get("text", "") for s in transcript_data])
        elif isinstance(transcript_data, dict):
            if "segments" in transcript_data:
                return " ".join(
                    [s.get("text", "") for s in transcript_data["segments"]]
                )
            elif "full_text" in transcript_data:
                return transcript_data["full_text"]
            elif "text" in transcript_data:
                return transcript_data["text"]

        return ""

    def _feed_document(self, document: Document) -> bool:
        """Feed document to backend."""
        if self.backend_client:
            result = self.backend_client.ingest_documents([document], self.schema_name)
            return result.get("success_count", 0) > 0
        return False

    def _feed_documents(
        self, documents: list[Document], errors: list | None = None
    ) -> int:
        """Feed a batch in one backend call; return the fed count.

        The backend names rejected documents in ``failed_documents`` —
        recording them into the caller's ``errors`` list keeps a partial
        feed from reporting as fully successful.
        """
        if self.backend_client and documents:
            result = self.backend_client.ingest_documents(documents, self.schema_name)
            failed = result.get("failed_documents") or []
            if failed:
                self.logger.error(
                    "%d/%d documents rejected by the backend for schema %s",
                    len(failed),
                    len(documents),
                    self.schema_name,
                )
                if errors is not None:
                    for failed_doc in failed:
                        if isinstance(failed_doc, dict):
                            doc_id = failed_doc.get("id", "<unknown>")
                            reason = failed_doc.get("error", "unknown error")
                        else:
                            doc_id, reason = failed_doc, "unknown error"
                        errors.append(
                            failure_record(str(doc_id), "FeedRejected", str(reason))
                        )
            return int(result.get("success_count", 0))
        return 0
