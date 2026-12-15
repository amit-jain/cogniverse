#!/usr/bin/env python3
"""
Strategy implementations extending BaseStrategy.

These strategies work with the pluggable ProcessorManager.
Supports video, image, audio, document, and code content types.
"""

import asyncio
from pathlib import Path
from typing import Any, Literal

from cogniverse_core.common.media import DEFAULT_VIDEO_EXTENSIONS
from cogniverse_core.common.models.model_loaders import (
    SEGMENT_OVERLAP_SECONDS,
    SEGMENT_SECONDS,
)
from cogniverse_foundation.config.unified_config import transcription_services_error

from .processor_base import BaseStrategy

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}
AUDIO_EXTENSIONS = {".mp3", ".wav", ".flac", ".ogg", ".m4a", ".aac", ".wma"}
DOCUMENT_EXTENSIONS = {".pdf", ".txt", ".md", ".docx", ".doc", ".rtf"}
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv"}
CODE_EXTENSIONS = {
    "python": {".py"},
    "javascript": {".js", ".jsx", ".mjs"},
    "typescript": {".ts", ".tsx"},
    "go": {".go"},
}
# The content type of an uploaded file, by suffix: an upload that names no
# profile goes to the default profile of this type.
UPLOAD_TYPE_EXTENSIONS = {
    "video": frozenset(DEFAULT_VIDEO_EXTENSIONS),
    "image": frozenset(IMAGE_EXTENSIONS),
    "audio": frozenset(AUDIO_EXTENSIONS),
    "document": frozenset(DOCUMENT_EXTENSIONS),
    "code": frozenset().union(*CODE_EXTENSIONS.values()),
}


def upload_content_type(filename: str | None) -> str | None:
    """The content type whose files carry ``filename``'s suffix, or None."""
    suffix = Path(filename or "").suffix.lower()
    for content_type, suffixes in UPLOAD_TYPE_EXTENSIONS.items():
        if suffix in suffixes:
            return content_type
    return None


def ingested_files(segmentation: BaseStrategy) -> tuple[str, frozenset[str]]:
    """What a segmentation strategy reads from one uploaded file: the kind
    of file, named for a person, and the suffixes it accepts (lowercase).

    Raises:
        ValueError: the strategy needs a processor no single file feeds.
    """
    requirements = segmentation.get_required_processors()
    if requirements.keys() & {"keyframe", "chunk", "single_vector"}:
        return "video", frozenset(DEFAULT_VIDEO_EXTENSIONS)
    if "document_file" in requirements:
        return "document", frozenset(DOCUMENT_EXTENSIONS)
    if "document_page" in requirements:
        return "PDF", frozenset({".pdf"})
    if "audio_file" in requirements:
        return "audio", frozenset(AUDIO_EXTENSIONS)
    if "image" in requirements:
        return "image", frozenset(IMAGE_EXTENSIONS)
    if "code_file" in requirements and isinstance(
        segmentation, CodeSegmentationStrategy
    ):
        return "source", frozenset(segmentation.get_supported_extensions())
    raise ValueError(
        f"{type(segmentation).__name__} reads no single uploaded file "
        f"(processors {sorted(requirements)})"
    )


def content_type_for_profile(
    profile_name: str, profile_config: dict[str, Any] | None = None
) -> str:
    """Derive the ingest content type from a profile.

    Profiles encode their media type in the profile / schema name
    (``document_*`` / ``audio_*`` / ``image_*`` / ``video_*``); anything else
    defaults to video. Callers may override explicitly.
    """
    schema = (profile_config or {}).get("schema_name", "") or ""
    name = f"{profile_name} {schema}".lower()
    if "document" in name:
        return "document"
    if "audio" in name:
        return "audio"
    if "image" in name:
        return "image"
    return "video"


def discover_ingestible_files(content_dir: Path, content_type: str) -> list[Path]:
    """Discover ingestible items in a directory for a content type.

    Video yields one entry per video file (each processed independently);
    image/audio/document yield the directory itself, which the per-type strategy
    expands into individual items. The REST ingestion path previously hard-globbed
    ``**/*.mp4`` for every profile, so non-video ingestion discovered zero files.
    """
    if content_type in ("image", "audio", "document"):
        return [content_dir]
    files: list[Path] = []
    for ext in VIDEO_EXTENSIONS:
        files.extend(content_dir.glob(f"**/*{ext}"))
    return sorted(files)


class FrameSegmentationStrategy(BaseStrategy):
    """Extract frames from video (e.g., for ColPali)."""

    def __init__(
        self, fps: float = 0.5, threshold: float = 0.999, max_frames: int = 3000
    ):
        self.fps = fps
        self.threshold = threshold
        self.max_frames = max_frames

    def get_required_processors(self) -> dict[str, dict[str, Any]]:
        """Frame segmentation requires keyframe processor."""
        return {
            "keyframe": {
                "fps": self.fps,
                "threshold": self.threshold,
                "max_frames": self.max_frames,
            }
        }


class ChunkSegmentationStrategy(BaseStrategy):
    """Extract video chunks (e.g., for ColQwen, EmbeddingGemma 2)."""

    def __init__(
        self,
        chunk_duration: float = 30.0,
        chunk_overlap: float = 0.0,
        cache_chunks: bool = True,
    ):
        self.chunk_duration = chunk_duration
        self.chunk_overlap = chunk_overlap
        self.cache_chunks = cache_chunks

    def get_required_processors(self) -> dict[str, dict[str, Any]]:
        """Chunk segmentation requires chunk processor."""
        return {
            "chunk": {
                "chunk_duration": self.chunk_duration,
                "chunk_overlap": self.chunk_overlap,
                "cache_chunks": self.cache_chunks,
            }
        }


class SingleVectorSegmentationStrategy(BaseStrategy):
    """Process video for single-vector embeddings (e.g., EmbeddingGemma 2)."""

    def __init__(
        self,
        strategy: Literal["chunks", "windows", "global"] = "chunks",
        segment_duration: float = SEGMENT_SECONDS,
        segment_overlap: float = SEGMENT_OVERLAP_SECONDS,
    ):
        self.strategy = strategy
        self.segment_duration = segment_duration
        self.segment_overlap = segment_overlap

    def get_required_processors(self) -> dict[str, dict[str, Any]]:
        """Single-vector segmentation requires single-vector processor."""
        return {
            "single_vector": {
                "strategy": self.strategy,
                "segment_duration": self.segment_duration,
                "segment_overlap": self.segment_overlap,
            }
        }

    async def segment(
        self,
        video_path: Path,
        pipeline_context: Any,
        transcript_data: dict | None = None,
    ) -> dict[str, Any]:
        """Process video with single-vector processor."""
        if not hasattr(pipeline_context, "processor_manager"):
            raise ValueError("Pipeline context missing processor_manager")

        single_vector_processor = pipeline_context.processor_manager.get_processor(
            "single_vector"
        )

        if not single_vector_processor:
            raise ValueError(
                "No single-vector processor available in processor_manager"
            )

        # Hand the pipeline's artifact cache to the processor so repeated
        # segmentation of the same video/params serves from cache.
        if getattr(single_vector_processor, "cache", None) is None:
            single_vector_processor.cache = getattr(pipeline_context, "cache", None)

        processed_data = await asyncio.to_thread(
            single_vector_processor.process_video,
            video_path=video_path,
            transcript_data=transcript_data,
        )

        processed_data_serializable = processed_data.copy()
        processed_data_serializable["segments"] = [
            seg.to_dict() for seg in processed_data["segments"]
        ]

        return {"single_vector_processing": processed_data_serializable}


class AudioTranscriptionStrategy(BaseStrategy):
    """Transcribe audio from video.

    When ``inference_service`` is set (e.g. ``"vllm_asr"``), the
    AudioProcessor runs in remote mode: it POSTs the audio multipart
    to the vLLM Whisper pod's ``/v1/audio/transcriptions`` endpoint
    instead of loading a local Whisper model, after asking the voice
    detector of ``voice_detection_service`` (e.g. ``"clap_embed"``) what
    each chunk carries. The processor stays env-agnostic — ProcessorManager
    resolves each service name to a URL and substitutes ``endpoint`` and
    ``voice_endpoint`` into the processor config before construction.
    """

    def __init__(
        self,
        model: str = "base",
        language: str = "auto",
        inference_service: str | None = None,
        voice_detection_service: str | None = None,
    ):
        # Default to the "base" Whisper model (~150MB) to keep the ingestion
        # pod's memory footprint bounded. Profiles that genuinely need larger
        # accuracy should set "model": "large-v3" (3GB) or another tier
        # explicitly in the profile's strategy params.
        mismatch = transcription_services_error(
            inference_service, voice_detection_service
        )
        if mismatch:
            raise ValueError(mismatch)
        self.model = model
        self.language = language
        self.inference_service = inference_service
        self.voice_detection_service = voice_detection_service

    def get_required_processors(self) -> dict[str, dict[str, Any]]:
        """Audio transcription requires audio processor."""
        config: dict[str, Any] = {"model": self.model, "language": self.language}
        if self.inference_service:
            config["inference_service"] = self.inference_service
            config["voice_detection_service"] = self.voice_detection_service
        return {"audio": config}


class VLMDescriptionStrategy(BaseStrategy):
    """Generate descriptions via an OpenAI-compatible /v1 VLM endpoint."""

    def __init__(
        self,
        vlm_endpoint: str,
        batch_size: int = 500,
        timeout: int = 10800,
        vlm_concurrency: int = 8,
    ):
        self.vlm_endpoint = vlm_endpoint
        self.batch_size = batch_size
        self.timeout = timeout
        self.vlm_concurrency = vlm_concurrency

    def get_required_processors(self) -> dict[str, dict[str, Any]]:
        """VLM description requires VLM processor."""
        return {
            "vlm": {
                "vlm_endpoint": self.vlm_endpoint,
                "batch_size": self.batch_size,
                "timeout": self.timeout,
                "vlm_concurrency": self.vlm_concurrency,
            }
        }

    async def generate_descriptions(
        self,
        segments: Any,
        video_path: Path,
        pipeline_context: Any,
        options: dict[str, Any],
    ) -> dict[str, Any]:
        """Generate frame descriptions via the VLM processor."""
        if not hasattr(pipeline_context, "processor_manager"):
            raise ValueError("Pipeline context missing processor_manager")
        processor = pipeline_context.processor_manager.get_processor("vlm")
        if processor is None:
            raise ValueError(
                f"VLMDescriptionStrategy requires a 'vlm' processor but none was "
                f"initialised in ProcessorManager for profile "
                f"{getattr(pipeline_context, 'schema_name', 'unknown')!r}."
            )
        # Sync VLM HTTP call (multi-hour timeout) — keep off the event loop.
        return await asyncio.to_thread(processor.generate_descriptions, segments)


class ChunkDescriptionStrategy(BaseStrategy):
    """Describe each chunk of a video from frames spread over it, through the
    vision chat service the profile names under
    ``inference_services.description``."""

    def __init__(
        self,
        inference_service: str | None = None,
        frames: int = 4,
        in_flight: int = 2,
        timeout: float = 120.0,
    ):
        self.inference_service = inference_service
        self.frames = frames
        self.in_flight = in_flight
        self.timeout = timeout

    def get_required_processors(self) -> dict[str, dict[str, Any]]:
        config: dict[str, Any] = {
            "frames": self.frames,
            "in_flight": self.in_flight,
            "timeout": self.timeout,
        }
        if self.inference_service:
            config["inference_service"] = self.inference_service
            config["service_name"] = self.inference_service
        return {"chunk_description": config}

    async def generate_descriptions(
        self,
        segments: Any,
        video_path: Path,
        pipeline_context: Any,
        options: dict[str, Any],
    ) -> dict[str, Any]:
        processor = pipeline_context.processor_manager.get_processor(
            "chunk_description"
        )
        if processor is None:
            raise ValueError(
                "ChunkDescriptionStrategy requires a 'chunk_description' "
                "processor but none was initialised for profile "
                f"{getattr(pipeline_context, 'schema_name', 'unknown')!r}: name "
                "the service under the profile's inference_services.description."
            )
        return await asyncio.to_thread(processor.describe_chunks, video_path, segments)


class NoDescriptionStrategy(BaseStrategy):
    """No descriptions needed."""

    def get_required_processors(self) -> dict[str, dict[str, Any]]:
        """No processors required."""
        return {}


class NoTranscriptionStrategy(BaseStrategy):
    """No transcription needed (for non-video content like images)."""

    def get_required_processors(self) -> dict[str, dict[str, Any]]:
        return {}


class ImageSegmentationStrategy(BaseStrategy):
    """Load images from a directory and present them as keyframes for ColPali embedding.

    Each image becomes one "keyframe" in the same format that FrameSegmentationStrategy
    produces, so the downstream MultiVectorEmbeddingStrategy works unchanged.
    """

    def __init__(self, max_images: int = 10000, inference_service: str | None = None):
        self.max_images = max_images
        self.inference_service = inference_service

    def get_required_processors(self) -> dict[str, dict[str, Any]]:
        """Image segmentation uses a special 'image' processor key so
        ProcessingStrategySet dispatches to _process_segmentation correctly."""
        config: dict[str, Any] = {"max_images": self.max_images}
        if self.inference_service:
            config["inference_service"] = self.inference_service
        return {"image": config}


class AudioFileSegmentationStrategy(BaseStrategy):
    """Discover audio files in a directory for audio ingestion.

    Each audio file becomes one item for transcription and embedding.
    Analogous to ImageSegmentationStrategy for images.
    """

    def __init__(self, max_files: int = 10000):
        self.max_files = max_files

    def get_required_processors(self) -> dict[str, dict[str, Any]]:
        return {"audio_file": {"max_files": self.max_files}}


class AudioEmbeddingStrategy(BaseStrategy):
    """Generate acoustic (CLAP 512-dim) and ColBERT semantic (128-dim multi-vector) embeddings for audio.

    Models are loaded through the model loader infrastructure:
    - CLAP: Loaded by AudioEmbeddingGenerator (lazy, via transformers)
    - ColBERT: Loaded by ModelLoaderFactory → ColBERTModelLoader in EmbeddingGeneratorImpl

    This strategy wraps the results and delegates to the pipeline's embedding generator.
    """

    def __init__(
        self,
        clap_model: str = "laion/clap-htsat-unfused",
        colbert_model: str = "lightonai/LateOn",
    ):
        self.clap_model = clap_model
        self.colbert_model = colbert_model

    def get_required_processors(self) -> dict[str, dict[str, Any]]:
        return {
            "embedding": {
                "type": "audio",
                "clap_model": self.clap_model,
                "colbert_model": self.colbert_model,
            }
        }

    async def generate_embeddings_with_processor(
        self, results: dict[str, Any], pipeline_context: Any
    ) -> dict[str, Any]:
        """Delegate to pipeline_context.generate_embeddings() which routes through EmbeddingGeneratorImpl."""
        if not hasattr(pipeline_context, "video_path"):
            raise AttributeError(
                "AudioEmbeddingStrategy requires pipeline_context.video_path to be set. "
                "Ensure the pipeline context carries a 'video_path' attribute pointing to the content path."
            )
        wrapped_results = {
            "video_id": pipeline_context.video_path.stem,
            "video_path": str(pipeline_context.video_path),
            "results": results,
            "audio_files": results.get("audio_files", []),
            "transcript": results.get("transcript", {}),
        }
        return await pipeline_context.generate_embeddings(wrapped_results)


class DocumentSegmentationStrategy(BaseStrategy):
    """Discover document files in a directory for text-based ingestion.

    Each document file is discovered and its text extracted for embedding.
    Supports PDF (via PyPDF2), plain text, and markdown files.
    """

    def __init__(self, max_files: int = 10000):
        self.max_files = max_files

    def get_required_processors(self) -> dict[str, dict[str, Any]]:
        return {"document_file": {"max_files": self.max_files}}


class DocumentVisualSegmentationStrategy(BaseStrategy):
    """Render PDF pages to images for ColPali page-as-image ingestion.

    Each PDF page becomes one page image (via pdf2image/poppler) that the
    downstream DocumentVisualEmbeddingStrategy embeds with ColPali, analogous
    to how ImageSegmentationStrategy presents images as keyframes.
    """

    def __init__(self, max_files: int = 10000, dpi: int = 150):
        self.max_files = max_files
        self.dpi = dpi

    def get_required_processors(self) -> dict[str, dict[str, Any]]:
        return {"document_page": {"max_files": self.max_files, "dpi": self.dpi}}


class CodeSegmentationStrategy(BaseStrategy):
    """Parse source code files into AST-aware chunks using tree-sitter.

    Each source file is parsed into function, method, class, and top-level
    variable segments. The structured text per chunk includes: name + signature +
    docstring + body — the same representation colgrep uses.

    Walks directories, respects .gitignore, filters by language extensions.
    """

    def __init__(
        self,
        languages: list[str] | None = None,
        max_files: int = 50000,
    ):
        self.languages = languages or ["python", "typescript", "go", "javascript"]
        self.max_files = max_files

    def get_required_processors(self) -> dict[str, dict[str, Any]]:
        return {
            "code_file": {
                "languages": self.languages,
                "max_files": self.max_files,
            }
        }

    def get_supported_extensions(self) -> set[str]:
        """Return the union of file extensions for configured languages."""
        exts: set[str] = set()
        for lang in self.languages:
            exts.update(CODE_EXTENSIONS.get(lang, set()))
        return exts

    @staticmethod
    def _get_language(lang_name: str):
        """Load a tree-sitter Language object for the given language name."""
        import tree_sitter

        lang_modules = {
            "python": "tree_sitter_python",
            "javascript": "tree_sitter_javascript",
            "typescript": "tree_sitter_typescript",
            "go": "tree_sitter_go",
        }
        module_name = lang_modules.get(lang_name)
        if not module_name:
            raise ValueError(f"Unsupported language: {lang_name}")

        import importlib

        mod = importlib.import_module(module_name)

        if lang_name == "typescript":
            return tree_sitter.Language(mod.language_typescript())
        return tree_sitter.Language(mod.language())

    @staticmethod
    def _lang_for_extension(ext: str) -> str | None:
        """Return the language name for a file extension."""
        for lang, exts in CODE_EXTENSIONS.items():
            if ext in exts:
                return lang
        return None

    def parse_file(self, file_path: Path) -> list[dict[str, Any]]:
        """Parse a single source file into AST chunks.

        Returns a list of segment dicts with keys:
            content, metadata (file, type, name, signature, line_start, line_end)
        """
        import tree_sitter

        ext = file_path.suffix.lower()
        lang_name = self._lang_for_extension(ext)
        if not lang_name or lang_name not in self.languages:
            return []

        source_bytes = file_path.read_bytes()
        if not source_bytes.strip():
            return []

        language = self._get_language(lang_name)
        parser = tree_sitter.Parser(language)
        tree = parser.parse(source_bytes)

        segments = []
        self._extract_segments(tree.root_node, source_bytes, file_path, segments)
        segments.extend(
            self._module_variables(tree.root_node, source_bytes, file_path, lang_name)
        )
        segments.sort(key=lambda segment: segment["metadata"]["line_start"])

        if not segments:
            text = source_bytes.decode("utf-8", errors="replace")
            segments.append(
                {
                    "content": text,
                    "metadata": {
                        "file": str(file_path),
                        "type": "module",
                        "name": file_path.stem,
                        "signature": "",
                        "line_start": 1,
                        "line_end": text.count("\n") + 1,
                        "language": lang_name,
                    },
                }
            )

        return segments

    def _extract_segments(
        self,
        node,
        source: bytes,
        file_path: Path,
        segments: list[dict[str, Any]],
    ) -> None:
        """Recursively extract function/class/method segments from AST."""
        lang_name = self._lang_for_extension(file_path.suffix.lower()) or "unknown"

        extractable_types = {
            "function_definition",  # Python
            "class_definition",  # Python
            "function_declaration",  # JS/TS/Go
            "method_definition",  # JS/TS
            "class_declaration",  # JS/TS
            "arrow_function",  # JS/TS (only named, via parent)
            "type_declaration",  # Go
            "method_declaration",  # Go
        }

        if node.type in extractable_types:
            text = source[node.start_byte : node.end_byte].decode(
                "utf-8", errors="replace"
            )
            name = self._extract_name(node)
            signature = self._extract_signature(node, source)
            seg_type = "class" if "class" in node.type else "function"

            segments.append(
                {
                    "content": text,
                    "metadata": {
                        "file": str(file_path),
                        "type": seg_type,
                        "name": name,
                        "signature": signature,
                        "line_start": node.start_point[0] + 1,
                        "line_end": node.end_point[0] + 1,
                        "language": lang_name,
                    },
                }
            )

            # For classes, also extract child methods
            if "class" in node.type:
                for child in node.children:
                    if child.type in (
                        "block",
                        "class_body",
                        "declaration_list",
                    ):
                        self._extract_segments(child, source, file_path, segments)
                return

        for child in node.children:
            self._extract_segments(child, source, file_path, segments)

    _VARIABLE_STATEMENTS = {
        "lexical_declaration",  # JS/TS
        "variable_declaration",  # JS/TS
        "var_declaration",  # Go
        "const_declaration",  # Go
    }
    _VARIABLE_SPECS = {"variable_declarator", "var_spec", "const_spec"}
    _FUNCTION_VALUES = {"arrow_function", "function_expression", "class"}

    def _module_variables(
        self, root, source: bytes, file_path: Path, lang_name: str
    ) -> list[dict[str, Any]]:
        """One segment per top-level assignment or variable declaration.
        Declarations whose value is a function are left to the function walk."""
        segments = []
        for statement in root.children:
            name = self._module_variable_name(statement)
            if name is None:
                continue
            text = source[statement.start_byte : statement.end_byte].decode(
                "utf-8", errors="replace"
            )
            segments.append(
                {
                    "content": text,
                    "metadata": {
                        "file": str(file_path),
                        "type": "variable",
                        "name": name,
                        "signature": text.split("\n", 1)[0],
                        "line_start": statement.start_point[0] + 1,
                        "line_end": statement.end_point[0] + 1,
                        "language": lang_name,
                    },
                }
            )
        return segments

    @classmethod
    def _module_variable_name(cls, statement) -> str | None:
        """The first name a top-level statement binds, or None when it is not
        a variable binding."""
        node = statement
        if node.type == "export_statement":
            node = node.child_by_field_name("declaration")
            if node is None:
                return None
        if node.type == "expression_statement" and node.named_child_count == 1:
            assignment = node.named_children[0]
            target = assignment.child_by_field_name("left")
            if (
                assignment.type != "assignment"
                or assignment.child_by_field_name("right") is None
                or target.type not in ("identifier", "pattern_list", "tuple_pattern")
            ):
                return None
            first = target if target.type == "identifier" else target.named_children[0]
            return first.text.decode("utf-8", errors="replace")
        if node.type not in cls._VARIABLE_STATEMENTS:
            return None
        specs = [c for c in node.named_children if c.type in cls._VARIABLE_SPECS]
        if not specs or any(
            value is not None and value.type in cls._FUNCTION_VALUES
            for value in (spec.child_by_field_name("value") for spec in specs)
        ):
            return None
        return (
            specs[0].child_by_field_name("name").text.decode("utf-8", errors="replace")
        )

    @staticmethod
    def _extract_name(node) -> str:
        """Extract the name identifier from an AST node."""
        for child in node.children:
            if child.type in (
                "identifier",
                "name",
                "property_identifier",
                "field_identifier",
                "type_identifier",
            ):
                return child.text.decode("utf-8", errors="replace")
            if child.type == "type_spec":
                for gc in child.children:
                    if gc.type == "type_identifier":
                        return gc.text.decode("utf-8", errors="replace")
        return "<anonymous>"

    @staticmethod
    def _extract_signature(node, source: bytes) -> str:
        """Extract the function/method signature (first line up to body)."""
        start = node.start_byte
        # Find the body child to know where signature ends
        for child in node.children:
            if child.type in (
                "block",
                "statement_block",
                "class_body",
                "declaration_list",
                "function_body",
            ):
                sig = (
                    source[start : child.start_byte]
                    .decode("utf-8", errors="replace")
                    .strip()
                )
                return sig

        # Fallback: first line
        text = source[node.start_byte : node.end_byte].decode("utf-8", errors="replace")
        return text.split("\n")[0].strip()


class DocumentTextEmbeddingStrategy(BaseStrategy):
    """Embed document text with the profile's text model: ColBERT token
    vectors (``model_loader: colbert``) or pplx-embed 8-bit vectors
    (``model_loader: pplx_embed``).

    The model is loaded through ModelLoaderFactory in EmbeddingGeneratorImpl.
    This strategy only wraps the results and delegates embedding generation
    to the pipeline's embedding generator.
    """

    def __init__(
        self,
        colbert_model: str = "lightonai/LateOn",
        inference_service: str | None = None,
    ):
        self.colbert_model = colbert_model
        self.inference_service = inference_service

    def get_required_processors(self) -> dict[str, dict[str, Any]]:
        config: dict[str, Any] = {
            "type": "document_text",
            "colbert_model": self.colbert_model,
        }
        if self.inference_service:
            config["inference_service"] = self.inference_service
        return {"embedding": config}

    async def generate_embeddings_with_processor(
        self, results: dict[str, Any], pipeline_context: Any
    ) -> dict[str, Any]:
        """Delegate to pipeline_context.generate_embeddings() which routes through EmbeddingGeneratorImpl."""
        if not hasattr(pipeline_context, "video_path"):
            raise AttributeError(
                "DocumentTextEmbeddingStrategy requires pipeline_context.video_path to be set. "
                "Ensure the pipeline context carries a 'video_path' attribute pointing to the content path."
            )
        wrapped_results = {
            "video_id": pipeline_context.video_path.stem,
            "video_path": str(pipeline_context.video_path),
            "results": results,
            "document_files": results.get("document_files", []),
        }
        return await pipeline_context.generate_embeddings(wrapped_results)


class DocumentVisualEmbeddingStrategy(BaseStrategy):
    """Generate Tomoro ColQwen3 embeddings (320 dimensions per PDF-page patch).

    Each rendered page image is embedded by EmbeddingGeneratorImpl through the
    ColPali-family loader. This strategy wraps the page list and delegates
    embedding generation to the pipeline's embedding generator.
    """

    def __init__(
        self,
        colpali_model: str = "TomoroAI/tomoro-colqwen3-embed-4b",
        inference_service: str | None = None,
    ):
        self.colpali_model = colpali_model
        self.inference_service = inference_service

    def get_required_processors(self) -> dict[str, dict[str, Any]]:
        config: dict[str, Any] = {
            "type": "document_visual",
            "colpali_model": self.colpali_model,
        }
        if self.inference_service:
            config["inference_service"] = self.inference_service
        return {"embedding": config}

    async def generate_embeddings_with_processor(
        self, results: dict[str, Any], pipeline_context: Any
    ) -> dict[str, Any]:
        """Delegate to pipeline_context.generate_embeddings() which routes through EmbeddingGeneratorImpl."""
        if not hasattr(pipeline_context, "video_path"):
            raise AttributeError(
                "DocumentVisualEmbeddingStrategy requires pipeline_context.video_path to be set. "
                "Ensure the pipeline context carries a 'video_path' attribute pointing to the content path."
            )
        wrapped_results = {
            "video_id": pipeline_context.video_path.stem,
            "video_path": str(pipeline_context.video_path),
            "results": results,
            "document_pages": results.get("document_pages", []),
        }
        return await pipeline_context.generate_embeddings(wrapped_results)


class MultiVectorEmbeddingStrategy(BaseStrategy):
    """Generate multi-vector embeddings."""

    def __init__(self, inference_service: str | None = None):
        self.inference_service = inference_service

    def get_required_processors(self) -> dict[str, dict[str, Any]]:
        """Multi-vector embedding uses the generic embedding generator."""
        config: dict[str, Any] = {"type": "multi_vector"}
        if self.inference_service:
            config["inference_service"] = self.inference_service
        return {"embedding": config}

    async def generate_embeddings_with_processor(
        self, results: dict[str, Any], pipeline_context: Any
    ) -> dict[str, Any]:
        """Generate embeddings using pipeline context."""
        if not hasattr(pipeline_context, "video_path"):
            raise AttributeError(
                "MultiVectorEmbeddingStrategy requires pipeline_context.video_path to be set. "
                "Ensure the pipeline context carries a 'video_path' attribute pointing to the content path."
            )
        wrapped_results = {
            "video_id": pipeline_context.video_path.stem,
            "video_path": str(pipeline_context.video_path),
            "results": results,
        }

        return await pipeline_context.generate_embeddings(wrapped_results)


class SingleVectorEmbeddingStrategy(BaseStrategy):
    """Generate single-vector embeddings."""

    def __init__(self, inference_service: str | None = None):
        self.inference_service = inference_service

    def get_required_processors(self) -> dict[str, dict[str, Any]]:
        """Single-vector embedding uses the generic embedding generator."""
        config: dict[str, Any] = {"type": "single_vector"}
        if self.inference_service:
            config["inference_service"] = self.inference_service
        return {"embedding": config}

    async def generate_embeddings_with_processor(
        self, results: dict[str, Any], pipeline_context: Any
    ) -> dict[str, Any]:
        """Generate embeddings using pipeline context."""
        if not hasattr(pipeline_context, "video_path"):
            raise AttributeError(
                "SingleVectorEmbeddingStrategy requires pipeline_context.video_path to be set. "
                "Ensure the pipeline context carries a 'video_path' attribute pointing to the content path."
            )
        wrapped_results = {
            "video_id": pipeline_context.video_path.stem,
            "video_path": str(pipeline_context.video_path),
            "results": {},
        }

        if "single_vector_processing" in results:
            wrapped_results["results"]["single_vector_processing"] = results[
                "single_vector_processing"
            ]
        if "transcript" in results:
            wrapped_results["results"]["transcript"] = results["transcript"]
        if "descriptions" in results:
            wrapped_results["results"]["descriptions"] = results["descriptions"]

        return await pipeline_context.generate_embeddings(wrapped_results)


class CodeTextEmbeddingStrategy(BaseStrategy):
    """Generate ColBERT multi-vector embeddings (48-dim per token) for source code.

    Uses LateOn-Code-edge (or another ColBERT model) loaded through
    ModelLoaderFactory → ColBERTModelLoader in EmbeddingGeneratorImpl.
    Wraps code segments and delegates to pipeline_context.generate_embeddings().
    """

    def __init__(
        self,
        colbert_model: str = "lightonai/LateOn-Code-edge",
    ):
        self.colbert_model = colbert_model

    def get_required_processors(self) -> dict[str, dict[str, Any]]:
        return {
            "embedding": {
                "type": "code_text",
                "colbert_model": self.colbert_model,
            }
        }

    async def generate_embeddings_with_processor(
        self, results: dict[str, Any], pipeline_context: Any
    ) -> dict[str, Any]:
        """Delegate to pipeline_context.generate_embeddings()."""
        if not hasattr(pipeline_context, "video_path"):
            raise AttributeError(
                "CodeTextEmbeddingStrategy requires pipeline_context.video_path to be set. "
                "Ensure the pipeline context carries a 'video_path' attribute pointing to the content path."
            )
        wrapped_results = {
            "video_id": pipeline_context.video_path.stem,
            "video_path": str(pipeline_context.video_path),
            "results": results,
            "code_files": results.get("code_files", []),
        }
        return await pipeline_context.generate_embeddings(wrapped_results)
