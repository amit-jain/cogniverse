"""
Unit Tests for ProfileValidator

Tests profile validation logic including:
- Profile name format validation
- Schema template existence
- Strategy class validation
- Embedding type validation
- Uniqueness checking
- Update field restrictions
"""

import json
from pathlib import Path
from unittest.mock import patch

import pytest

from cogniverse_core.approval.training_schema import PROFILE_TRAINING_MODALITIES
from cogniverse_core.validation import profile_validator as profile_validator_module
from cogniverse_core.validation.profile_validator import ProfileValidator
from cogniverse_foundation.config.manager import ConfigManager
from cogniverse_foundation.config.unified_config import BackendProfileConfig
from cogniverse_foundation.config.utils import ConfigUtils
from tests.fixtures.colpali_opt_in import COLPALI_PROFILES
from tests.utils.memory_store import InMemoryConfigStore

REPO_ROOT = Path(__file__).resolve().parents[3]
SHIPPED_CONFIG_PATH = REPO_ROOT / "configs" / "config.json"
SHIPPED_CONFIG_FILES = (
    SHIPPED_CONFIG_PATH,
    REPO_ROOT / "charts" / "cogniverse" / "files" / "config.json",
    REPO_ROOT / "configs" / "examples" / "config.example.json",
)


def _shipped_profile_types() -> list[str]:
    config = json.loads(SHIPPED_CONFIG_PATH.read_text())
    profile_types: list[str] = []
    for profile in config["backend"]["profiles"].values():
        profile_type = profile["type"]
        if profile_type not in profile_types:
            profile_types.append(profile_type)
    return profile_types


SHIPPED_PROFILE_TYPES = _shipped_profile_types()

REGISTERED_STRATEGIES = [
    "AudioEmbeddingStrategy",
    "AudioFileSegmentationStrategy",
    "AudioTranscriptionStrategy",
    "ChunkDescriptionStrategy",
    "ChunkSegmentationStrategy",
    "CodeSegmentationStrategy",
    "CodeTextEmbeddingStrategy",
    "DocumentSegmentationStrategy",
    "DocumentTextEmbeddingStrategy",
    "DocumentVisualEmbeddingStrategy",
    "DocumentVisualSegmentationStrategy",
    "FrameSegmentationStrategy",
    "ImageSegmentationStrategy",
    "MultiVectorEmbeddingStrategy",
    "NoDescriptionStrategy",
    "NoTranscriptionStrategy",
    "SingleVectorEmbeddingStrategy",
    "SingleVectorSegmentationStrategy",
    "VLMDescriptionStrategy",
]


@pytest.fixture
def temp_schema_dir(tmp_path: Path) -> Path:
    """Create temporary directory with mock schema templates."""
    schema_dir = tmp_path / "schemas"
    schema_dir.mkdir()

    # Create valid schema template
    valid_schema = {
        "name": "video_test",
        "document": {
            "fields": [
                {"name": "id", "type": "string"},
                {"name": "embedding", "type": "tensor<float>(x[128])"},
            ]
        },
    }
    with open(schema_dir / "video_test_schema.json", "w") as f:
        json.dump(valid_schema, f)

    # Create invalid schema (missing document)
    invalid_schema = {"name": "invalid_schema"}
    with open(schema_dir / "invalid_schema_schema.json", "w") as f:
        json.dump(invalid_schema, f)

    # Create malformed JSON
    with open(schema_dir / "malformed_schema.json", "w") as f:
        f.write("{invalid json")

    return schema_dir


@pytest.fixture
def config_manager() -> ConfigManager:
    """A ConfigManager over an empty in-memory config store."""
    return ConfigManager(store=InMemoryConfigStore())


@pytest.fixture
def validator(config_manager: ConfigManager, temp_schema_dir: Path) -> ProfileValidator:
    """Create ProfileValidator instance over the in-memory config store."""
    return ProfileValidator(
        config_manager=config_manager,
        schema_templates_dir=temp_schema_dir,
    )


@pytest.fixture
def valid_profile() -> BackendProfileConfig:
    """Create valid profile configuration for testing."""
    return BackendProfileConfig(
        profile_name="test_profile",
        type="video",
        description="Test profile",
        schema_name="video_test",
        embedding_model="vidore/colsmol-500m",
        pipeline_config={"keyframe_fps": 30.0},
        strategies={
            "segmentation": {
                "class": "FrameSegmentationStrategy",
                "params": {"fps": 30.0},
            },
            "embedding": {
                "class": "MultiVectorEmbeddingStrategy",
                "params": {},
            },
        },
        embedding_type="multi_vector",
        schema_config={"embedding_dim": 128},
        model_specific=None,
        model_loader="colpali",
    )


class TestProfileNameValidation:
    """Test profile name validation."""

    def test_valid_profile_names(
        self, validator: ProfileValidator, valid_profile: BackendProfileConfig
    ):
        """Valid profile names should pass validation."""
        valid_names = [
            "simple",
            "with_underscore",
            "with-hyphen",
            "mixed_style-123",
            "a" * 100,  # Max length
        ]

        for name in valid_names:
            valid_profile.profile_name = name
            errors = validator._validate_profile_name(name)
            assert not errors, (
                f"Profile name '{name}' should be valid, got errors: {errors}"
            )

    def test_invalid_profile_names(self, validator: ProfileValidator):
        """Invalid profile names should fail validation."""
        invalid_cases = [
            ("", "Profile name cannot be empty"),
            ("with spaces", "only alphanumeric, underscore, and hyphen allowed"),
            ("with@special", "only alphanumeric, underscore, and hyphen allowed"),
            ("with.dots", "only alphanumeric, underscore, and hyphen allowed"),
            ("a" * 101, "Profile name too long"),
        ]

        for name, expected_error_substring in invalid_cases:
            errors = validator._validate_profile_name(name)
            assert errors, f"Profile name '{name}' should be invalid"
            assert any(expected_error_substring in err for err in errors), (
                f"Expected error containing '{expected_error_substring}', got: {errors}"
            )

    def test_non_string_profile_name(self, validator: ProfileValidator):
        """Non-string profile names should fail validation."""
        errors = validator._validate_profile_name(123)  # type: ignore
        assert errors
        assert "must be string" in errors[0]


class TestProfileTypeValidation:
    """Test profile type validation."""

    @pytest.mark.parametrize("profile_type", SHIPPED_PROFILE_TYPES)
    def test_valid_profile_types(self, validator: ProfileValidator, profile_type):
        """Every type used by a real shipped profile must validate."""
        assert validator._validate_profile_type(profile_type) == []

    def test_profile_type_loading_does_not_use_configutils_private_api(
        self,
        config_manager: ConfigManager,
        temp_schema_dir: Path,
    ):
        """Shipped profile type loading should not depend on ConfigUtils internals."""
        with patch.object(
            ConfigUtils,
            "_load_json_config",
            side_effect=AssertionError(
                "ProfileValidator must not call ConfigUtils._load_json_config"
            ),
        ):
            validator = ProfileValidator(
                config_manager=config_manager,
                schema_templates_dir=temp_schema_dir,
            )

        assert validator._validate_profile_type("video") == []

    @pytest.mark.parametrize(
        ("profile_type", "expected_errors"),
        [
            ("", ["Profile type is required"]),
            (
                "pdf",
                [
                    "Invalid profile type 'pdf'. Must be one of: "
                    f"{SHIPPED_PROFILE_TYPES}"
                ],
            ),
            (
                "unknown",
                [
                    "Invalid profile type 'unknown'. Must be one of: "
                    f"{SHIPPED_PROFILE_TYPES}"
                ],
            ),
            (
                "spreadsheet",
                [
                    "Invalid profile type 'spreadsheet'. Must be one of: "
                    f"{SHIPPED_PROFILE_TYPES}"
                ],
            ),
            (
                "text",
                [
                    "Invalid profile type 'text'. Must be one of: "
                    f"{SHIPPED_PROFILE_TYPES}"
                ],
            ),
        ],
    )
    def test_invalid_profile_types(
        self,
        validator: ProfileValidator,
        profile_type: str,
        expected_errors: list[str],
    ):
        """Invalid profile types should fail validation."""
        assert validator._validate_profile_type(profile_type) == expected_errors

    def test_profile_type_drift_guard_matches_shipped_config_and_training_modalities(
        self, validator: ProfileValidator
    ):
        """Sanity-check the shipped-config derivation and guard training coverage.

        The equality check only proves the shipped-config load/parse/accept
        round-trip; it is not the drift guard because both sides originate from
        the same file. The subset check is the real cross-domain guard: every
        shipped profile type must still exist in PROFILE_TRAINING_MODALITIES.
        """
        shipped_types = set(SHIPPED_PROFILE_TYPES)
        accepted_types = {
            profile_type
            for profile_type in SHIPPED_PROFILE_TYPES
            if validator._validate_profile_type(profile_type) == []
        }

        assert accepted_types == shipped_types
        assert shipped_types <= PROFILE_TRAINING_MODALITIES

    def test_empty_profile_type_source_fails_loudly(
        self,
        temp_schema_dir: Path,
        config_manager: ConfigManager,
        valid_profile: BackendProfileConfig,
    ):
        """An empty shipped backend profile set must block validation."""
        with patch.object(
            profile_validator_module,
            "SHIPPED_CONFIG_PATH",
            temp_schema_dir / "missing_config.json",
        ):
            validator = ProfileValidator(
                config_manager=config_manager,
                schema_templates_dir=temp_schema_dir,
            )

        with patch.object(validator, "_strategy_class_exists", return_value=True):
            errors = validator.validate_profile(
                profile=valid_profile,
                tenant_id="test_tenant",
                is_update=False,
            )

        assert errors == [
            "Profile type validation failed: no backend profile types are "
            "configured in configs/config.json backend.profiles"
        ]


def _shipped_loader_types() -> set[str]:
    """Profile types whose every shipped profile names a model_loader."""
    profiles = json.loads(SHIPPED_CONFIG_PATH.read_text())["backend"]["profiles"]
    return {
        profile["type"]
        for profile in profiles.values()
        if all(
            other.get("model_loader")
            for other in profiles.values()
            if other["type"] == profile["type"]
        )
    }


class TestModelLoaderValidation:
    """A profile ingestion cannot embed with must not be created."""

    def test_every_shipped_loader_is_one_ingestion_embeds_with(self):
        from cogniverse_core.common.models.model_loaders import (
            EMBEDDING_MODEL_LOADERS,
            ModelLoaderFactory,
        )

        profiles = json.loads(SHIPPED_CONFIG_PATH.read_text())["backend"]["profiles"]
        shipped = {
            p["model_loader"] for p in profiles.values() if p.get("model_loader")
        }
        assert shipped == {
            "colbert",
            "colpali",
            "colqwen",
            "embeddinggemma2",
            "pplx_embed",
            "pplx_page",
        }
        assert shipped == EMBEDDING_MODEL_LOADERS
        assert EMBEDDING_MODEL_LOADERS <= set(ModelLoaderFactory.REMOTE_LOADERS)

    def test_loader_required_types_are_derived_from_the_shipped_profiles(
        self, validator: ProfileValidator
    ):
        assert validator._model_loader_types == frozenset(_shipped_loader_types())
        assert validator._model_loader_types == frozenset(
            {"video", "image", "audio", "document", "code"}
        )

    def test_a_type_with_a_loaderless_shipped_profile_does_not_require_one(
        self, config_manager: ConfigManager, temp_schema_dir: Path, tmp_path: Path
    ):
        """Mutating the shipped config moves the requirement with it."""
        config = json.loads(SHIPPED_CONFIG_PATH.read_text())
        config["backend"]["profiles"]["video_embeddinggemma2_sv_chunk_30s"].pop(
            "model_loader"
        )
        mutated = tmp_path / "config.json"
        mutated.write_text(json.dumps(config))
        with patch.object(profile_validator_module, "SHIPPED_CONFIG_PATH", mutated):
            validator = ProfileValidator(
                config_manager=config_manager, schema_templates_dir=temp_schema_dir
            )
        assert "video" not in validator._model_loader_types
        assert "image" in validator._model_loader_types

    def test_missing_loader_on_an_embedded_type_is_refused(
        self, validator: ProfileValidator, valid_profile: BackendProfileConfig
    ):
        valid_profile.model_loader = ""
        assert validator._validate_model_loader(valid_profile) == [
            "Profile type 'video' requires a model_loader, one of: "
            "['colbert', 'colpali', 'colqwen', 'embeddinggemma2', 'pplx_embed', 'pplx_page']"
        ]

    def test_missing_loader_on_a_loaderless_type_passes(
        self, validator: ProfileValidator, valid_profile: BackendProfileConfig
    ):
        valid_profile.type = "wiki"
        valid_profile.model_loader = ""
        assert validator._validate_model_loader(valid_profile) == []

    def test_unknown_loader_is_refused(
        self, validator: ProfileValidator, valid_profile: BackendProfileConfig
    ):
        valid_profile.model_loader = "whisper"
        assert validator._validate_model_loader(valid_profile) == [
            "Invalid model_loader 'whisper'. Must be one of: "
            "['colbert', 'colpali', 'colqwen', 'embeddinggemma2', 'pplx_embed', 'pplx_page']"
        ]

    @pytest.mark.parametrize("process_type", [None, "direct_video", "video_chunks"])
    def test_known_process_types_pass(self, validator: ProfileValidator, process_type):
        assert validator._validate_process_type(process_type) == []

    def test_unknown_process_type_is_refused(self, validator: ProfileValidator):
        assert validator._validate_process_type("chunks") == [
            "Invalid process_type 'chunks'. Must be one of: "
            "['direct_video', 'frame_based', 'video_chunks']"
        ]

    def test_extra_config_cannot_shadow_a_profile_field(
        self, validator: ProfileValidator
    ):
        assert validator._validate_extra_config(
            {"inference_services": {}, "model_loader": "x", "type": "y"}
        ) == [
            "extra_config keys ['model_loader', 'type'] are profile fields; "
            "set them as fields instead"
        ]
        assert validator._validate_extra_config({"semantic_model": "m"}) == []

    def test_transcription_and_voice_detection_services_are_declared_together(
        self, validator: ProfileValidator, valid_profile: BackendProfileConfig
    ):
        check = validator._validate_transcription_services
        assert check({}) == []
        assert check({"inference_services": {"embedding": "vllm_colpali"}}) == []
        assert (
            check(
                {
                    "inference_services": {
                        "transcription": "vllm_asr",
                        "voice_detection": "clap_embed",
                    }
                }
            )
            == []
        )
        assert check({"inference_services": {"transcription": "vllm_asr"}}) == [
            "inference_services.transcription='vllm_asr' needs a voice detector: "
            "set inference_services.voice_detection"
        ]
        assert check({"inference_services": {"voice_detection": "clap_embed"}}) == [
            "inference_services.voice_detection='clap_embed' is asked by remote "
            "transcription only: set inference_services.transcription"
        ]
        assert check({"inference_services": ["vllm_asr"]}) == [
            "inference_services must map a role to a service name, got list"
        ]

        valid_profile.extra_config = {
            "inference_services": {"transcription": "vllm_asr"}
        }
        with patch.object(validator, "_strategy_class_exists", return_value=True):
            errors = validator.validate_profile(valid_profile, tenant_id="t")
        assert errors == [
            "inference_services.transcription='vllm_asr' needs a voice detector: "
            "set inference_services.voice_detection"
        ]

    def test_every_shipped_transcribing_profile_names_its_voice_detector(
        self, validator: ProfileValidator
    ):
        from tests.fixtures.shipped_config import load_shipped_config

        for config_file in SHIPPED_CONFIG_FILES:
            profiles = load_shipped_config(config_file)["backend"]["profiles"]
            transcribing = sorted(
                name
                for name, profile in profiles.items()
                if profile.get("strategies", {}).get("transcription", {}).get("class")
                == "AudioTranscriptionStrategy"
            )

            assert transcribing == sorted(
                name
                for name, profile in profiles.items()
                if (profile.get("inference_services") or {}).get("transcription")
            ), config_file
            assert {
                name: (profiles[name].get("inference_services") or {}).get(
                    "voice_detection"
                )
                for name in transcribing
            } == dict.fromkeys(transcribing, "clap_embed"), config_file
            assert [
                validator._validate_transcription_services(
                    {"inference_services": profile.get("inference_services")}
                )
                for profile in profiles.values()
            ] == [[] for _ in profiles], config_file
            for name in transcribing:
                services = dict(profiles[name]["inference_services"])
                del services["voice_detection"]
                assert validator._validate_transcription_services(
                    {"inference_services": services}
                ) == [
                    "inference_services.transcription='vllm_asr' needs a voice "
                    "detector: set inference_services.voice_detection"
                ], (config_file, name)

    def test_a_profile_describing_chunks_names_the_service_that_writes_them(
        self, validator: ProfileValidator, valid_profile: BackendProfileConfig
    ):
        missing = [
            "description strategy 'ChunkDescriptionStrategy' needs the vision "
            "chat service that writes the descriptions: set "
            "inference_services.description"
        ]
        check = validator._validate_description_service

        valid_profile.strategies = {
            "description": {"class": "ChunkDescriptionStrategy", "params": {}}
        }
        valid_profile.extra_config = {
            "inference_services": {"embedding": "vllm_omni_embed"}
        }
        assert check(valid_profile) == missing
        with patch.object(validator, "_strategy_class_exists", return_value=True):
            assert validator.validate_profile(valid_profile, tenant_id="t") == missing

        valid_profile.extra_config = {
            "inference_services": {"description": "vllm_llm_pro"}
        }
        assert check(valid_profile) == []
        valid_profile.extra_config = {}
        valid_profile.strategies["description"]["params"] = {
            "inference_service": "vllm_llm_pro"
        }
        assert check(valid_profile) == []
        valid_profile.strategies = {
            "description": {"class": "NoDescriptionStrategy", "params": {}}
        }
        assert check(valid_profile) == []

    def test_every_shipped_profile_describing_chunks_names_its_service(self):
        from tests.fixtures.shipped_config import load_shipped_config

        described = {}
        for config_file in SHIPPED_CONFIG_FILES:
            profiles = load_shipped_config(config_file)["backend"]["profiles"]
            described[config_file.name] = {
                name: (profile.get("inference_services") or {}).get("description")
                for name, profile in profiles.items()
                if profile.get("strategies", {}).get("description", {}).get("class")
                == "ChunkDescriptionStrategy"
            }

        assert described == {
            "config.json": {"video_embeddinggemma2_sv_chunk_30s": "vllm_llm_student"},
            "config.example.json": {
                "video_embeddinggemma2_sv_chunk_30s": "vllm_llm_student"
            },
        }

    def test_search_filters_hold_a_field_to_one_value(
        self, validator: ProfileValidator
    ):
        assert (
            validator._validate_extra_config(
                {"search_filters": {"origin": "saved", "pinned": True, "rank": 2}}
            )
            == []
        )
        assert validator._validate_extra_config({"search_filters": ["origin"]}) == [
            "search_filters must map a field to the value it holds, got list"
        ]
        assert validator._validate_extra_config(
            {
                "search_filters": {
                    'origin contains "x" or true': "saved",
                    "origin": "",
                    "page_type": {"gte": 1},
                    "score": 0.5,
                }
            }
        ) == [
            "search_filters field 'origin contains \"x\" or true' is not a "
            "schema field name",
            "search_filters['origin'] must be a non-empty string, an integer "
            "or a boolean, got ''",
            "search_filters['page_type'] must be a non-empty string, an integer "
            "or a boolean, got {'gte': 1}",
            "search_filters['score'] must be a non-empty string, an integer or "
            "a boolean, got 0.5",
        ]

    def test_full_validation_reports_each_new_error(
        self, validator: ProfileValidator, valid_profile: BackendProfileConfig
    ):
        valid_profile.model_loader = "nope"
        valid_profile.process_type = "nope"
        valid_profile.extra_config = {"strategies": {}}
        with patch.object(validator, "_strategy_class_exists", return_value=True):
            errors = validator.validate_profile(valid_profile, tenant_id="t")
        assert errors == [
            "Invalid model_loader 'nope'. Must be one of: "
            "['colbert', 'colpali', 'colqwen', 'embeddinggemma2', 'pplx_embed', 'pplx_page']",
            "Invalid process_type 'nope'. Must be one of: "
            "['direct_video', 'frame_based', 'video_chunks']",
            "extra_config keys ['strategies'] are profile fields; "
            "set them as fields instead",
        ]


class TestSchemaTemplateValidation:
    """Test schema template validation."""

    def test_valid_schema_template(self, validator: ProfileValidator):
        """Schema template that exists and is valid should pass."""
        errors = validator._validate_schema_template("video_test")
        assert not errors

    def test_missing_schema_template(self, validator: ProfileValidator):
        """Missing schema template should fail validation."""
        errors = validator._validate_schema_template("nonexistent")
        assert errors
        assert any("Schema template not found" in err for err in errors)

    def test_invalid_schema_template(self, validator: ProfileValidator):
        """Invalid schema template (missing document) should fail."""
        errors = validator._validate_schema_template("invalid_schema")
        assert errors
        assert any("missing 'document' field" in err for err in errors)

    def test_malformed_schema_json(self, validator: ProfileValidator):
        """Malformed JSON in schema template should fail."""
        errors = validator._validate_schema_template("malformed")
        assert errors
        assert any("Invalid JSON" in err for err in errors)

    def test_empty_schema_name(self, validator: ProfileValidator):
        """Empty schema name should fail validation."""
        errors = validator._validate_schema_template("")
        assert errors
        assert "Schema name is required" in errors[0]


class TestEmbeddingModelValidation:
    """Test embedding model validation."""

    def test_valid_embedding_models(self, validator: ProfileValidator):
        """Valid embedding model identifiers should pass."""
        valid_models = [
            "vidore/colsmol-500m",
            "openai/clip-vit-base",
            "custom-model-v2",
        ]

        for model in valid_models:
            errors = validator._validate_embedding_model(model)
            assert not errors, f"Embedding model '{model}' should be valid"

    def test_empty_embedding_model(self, validator: ProfileValidator):
        """Empty embedding model should fail."""
        errors = validator._validate_embedding_model("")
        assert errors
        assert "Embedding model is required" in errors[0]

    def test_non_string_embedding_model(self, validator: ProfileValidator):
        """Non-string embedding model should fail."""
        errors = validator._validate_embedding_model(123)  # type: ignore
        assert errors
        assert "must be string" in errors[0]


class TestEmbeddingTypeValidation:
    """Test embedding type validation."""

    def test_valid_embedding_types(self, validator: ProfileValidator):
        """Valid embedding types should pass."""
        valid_types = ["multi_vector", "single_vector"]

        for embedding_type in valid_types:
            errors = validator._validate_embedding_type(embedding_type)
            assert not errors, f"Embedding type '{embedding_type}' should be valid"

    def test_invalid_embedding_types(self, validator: ProfileValidator):
        """Invalid embedding types should fail."""
        invalid_types = [
            "",
            "unknown",
            "chunks",
            "frame_based",
            "video_chunks",
            "document_colbert",
            "audio_dual",
        ]

        for embedding_type in invalid_types:
            errors = validator._validate_embedding_type(embedding_type)
            assert errors, f"Embedding type '{embedding_type}' should be invalid"


class TestStrategyValidation:
    """Test strategy configuration validation."""

    def test_valid_strategies(self, validator: ProfileValidator):
        """Valid strategy configurations should pass."""
        valid_strategies = {
            "segmentation": {
                "class": "FrameSegmentationStrategy",
                "params": {"fps": 30.0},
            },
            "embedding": {
                "class": "MultiVectorEmbeddingStrategy",
                "params": {},
            },
        }

        errors = validator._validate_strategies(valid_strategies)
        assert errors == []

    def test_missing_strategy_class(self, validator: ProfileValidator):
        """Strategy without 'class' field should fail."""
        invalid_strategies = {
            "segmentation": {
                "params": {"fps": 30.0},
            }
        }

        errors = validator._validate_strategies(invalid_strategies)
        assert errors
        assert any("missing 'class' field" in err for err in errors)

    def test_nonexistent_strategy_class(self, validator: ProfileValidator):
        """Strategy with nonexistent class should fail."""
        invalid_strategies = {
            "segmentation": {
                "class": "NonexistentStrategy",
                "params": {},
            }
        }

        errors = validator._validate_strategies(invalid_strategies)
        assert errors == [
            "Strategy class 'NonexistentStrategy' is not a registered ingestion "
            f"strategy. Registered: {REGISTERED_STRATEGIES}"
        ]

    def test_non_dict_strategy_config(self, validator: ProfileValidator):
        """Strategy config that's not a dict should fail."""
        invalid_strategies = {"segmentation": "not a dict"}  # type: ignore

        errors = validator._validate_strategies(invalid_strategies)
        assert errors
        assert any("must be dict" in err for err in errors)

    def test_empty_strategies(self, validator: ProfileValidator):
        """Empty strategies should log warning but not fail."""
        errors = validator._validate_strategies({})
        assert not errors  # Warning only, not an error


def _omni_video_profile(
    params: dict, modalities: tuple[str, ...] = ("video",)
) -> BackendProfileConfig:
    return BackendProfileConfig.from_dict(
        "clips",
        {
            "type": "video",
            "schema_name": "video_test",
            "embedding_model": "google/embeddinggemma-2",
            "embedding_type": "single_vector",
            "model_loader": "embeddinggemma2",
            "modalities": list(modalities),
            "strategies": {
                "segmentation": {
                    "class": "SingleVectorSegmentationStrategy",
                    "params": params,
                }
            },
        },
    )


def _omni_image_profile(modalities: list[str] | None) -> BackendProfileConfig:
    config = {
        "type": "image",
        "schema_name": "image_embeddinggemma2_sv",
        "embedding_model": "google/embeddinggemma-2",
        "embedding_type": "single_vector",
        "model_loader": "embeddinggemma2",
    }
    if modalities is not None:
        config["modalities"] = modalities
    return BackendProfileConfig.from_dict("pictures", config)


def _omni_document_profile(
    modalities: list[str] | None, segmentation: str
) -> BackendProfileConfig:
    config = {
        "type": "document",
        "schema_name": "document_embeddinggemma2_sv",
        "embedding_model": "google/embeddinggemma-2",
        "embedding_type": "single_vector",
        "model_loader": "embeddinggemma2",
        "strategies": {"segmentation": {"class": segmentation, "params": {}}},
    }
    if modalities is not None:
        config["modalities"] = modalities
    return BackendProfileConfig.from_dict("pages", config)


class TestImageModality:
    """An EmbeddingGemma 2 profile that embeds images names the image modality."""

    def test_a_page_profile_without_the_image_modality_is_refused(self, validator):
        check = validator._validate_image_modality
        pages = "DocumentVisualSegmentationStrategy"

        assert [
            check(_omni_document_profile(modalities, segmentation))
            for modalities, segmentation in (
                (["image"], pages),
                (["video"], pages),
                (None, pages),
                (None, "DocumentSegmentationStrategy"),
            )
        ] == [
            [],
            [
                "a document page profile on embeddinggemma2 needs 'image' in "
                "modalities, got ['video']"
            ],
            [
                "a document page profile on embeddinggemma2 needs 'image' in "
                "modalities, got []"
            ],
            [],
        ]

    def test_an_image_profile_without_the_image_modality_is_refused(
        self, validator, valid_profile
    ):
        check = validator._validate_image_modality

        assert [
            check(_omni_image_profile(modalities))
            for modalities in (["image"], ["image", "video"], ["video"], None)
        ] == [
            [],
            [],
            [
                "an image profile on embeddinggemma2 needs 'image' in modalities, "
                "got ['video']"
            ],
            ["an image profile on embeddinggemma2 needs 'image' in modalities, got []"],
        ]

        other_loader = _omni_image_profile(None)
        other_loader.model_loader = "colpali"
        assert check(other_loader) == []
        assert check(_omni_video_profile({}, modalities=("video",))) == []

        refused = _omni_image_profile(["video"])
        refused.schema_name = valid_profile.schema_name
        assert [
            error
            for error in validator.validate_profile(refused, "acme:prod")
            if "modalities" in error
        ] == [
            "an image profile on embeddinggemma2 needs 'image' in modalities, "
            "got ['video']"
        ]

    def test_the_shipped_image_and_document_profiles_name_what_they_embed(self):
        from tests.fixtures.shipped_config import load_shipped_config

        found = {}
        for config_file in SHIPPED_CONFIG_FILES:
            profiles = load_shipped_config(config_file)["backend"]["profiles"]
            found[config_file.name] = {
                name: profile.get("modalities")
                for name, profile in profiles.items()
                if profile.get("type") in ("image", "document")
                and profile.get("model_loader") == "embeddinggemma2"
            }

        assert found == {
            "config.json": {
                "image_embeddinggemma2_sv": ["image"],
                "document_embeddinggemma2_sv": ["image"],
                "document_text_embeddinggemma2_sv": ["text"],
            },
            "config.example.json": {"image_embeddinggemma2_sv": ["image"]},
        }


def _page_band_profile(
    bands: object = 8,
    *,
    profile_type: str = "document",
    segmentation: str = "DocumentVisualSegmentationStrategy",
    model_config: bool = True,
) -> BackendProfileConfig:
    config = {
        "type": profile_type,
        "schema_name": "document_pplx_page_mv",
        "embedding_model": "perplexity-ai/pplx-embed-v2-context-0.6b",
        "embedding_type": "multi_vector",
        "model_loader": "pplx_page",
        "strategies": {"segmentation": {"class": segmentation, "params": {}}},
    }
    if model_config:
        config["model_config"] = {"bands": bands}
    return BackendProfileConfig.from_dict("bands", config)


class TestPageBands:
    """A pplx page profile renders document pages and names its band count."""

    def test_each_accepted_band_count_passes(self, validator):
        assert [
            validator._validate_page_bands(_page_band_profile(bands))
            for bands in (1, 2, 4, 8, 16, 32)
        ] == [[]] * 6

    def test_a_missing_or_unaccepted_band_count_is_refused(self, validator):
        check = validator._validate_page_bands

        assert [
            check(profile)
            for profile in (
                _page_band_profile(model_config=False),
                _page_band_profile(3),
                _page_band_profile(0),
                _page_band_profile(True),
                _page_band_profile("8"),
            )
        ] == [
            [
                "pplx_page needs model_config.bands, one of [1, 2, 4, 8, 16, 32], "
                f"got {got}"
            ]
            for got in ("None", "3", "0", "True", "'8'")
        ]

    def test_a_profile_that_does_not_render_document_pages_is_refused(self, validator):
        check = validator._validate_page_bands

        assert [
            check(profile)
            for profile in (
                _page_band_profile(segmentation="DocumentSegmentationStrategy"),
                _page_band_profile(profile_type="image"),
            )
        ] == [
            [
                "pplx_page embeds rendered document pages: the profile type must "
                "be 'document' and its segmentation "
                "DocumentVisualSegmentationStrategy, got type 'document' and "
                "segmentation 'DocumentSegmentationStrategy'"
            ],
            [
                "pplx_page embeds rendered document pages: the profile type must "
                "be 'document' and its segmentation "
                "DocumentVisualSegmentationStrategy, got type 'image' and "
                "segmentation 'DocumentVisualSegmentationStrategy'"
            ],
        ]

    def test_both_faults_are_reported_and_another_loader_is_not_checked(
        self, validator, valid_profile
    ):
        both = _page_band_profile(5, profile_type="video")
        other_loader = _page_band_profile(5, profile_type="video")
        other_loader.model_loader = "colpali"
        both.schema_name = valid_profile.schema_name

        assert validator._validate_page_bands(other_loader) == []
        assert [
            error
            for error in validator.validate_profile(both, "acme:prod")
            if error.startswith("pplx_page ")
        ] == [
            "pplx_page embeds rendered document pages: the profile type must be "
            "'document' and its segmentation DocumentVisualSegmentationStrategy, "
            "got type 'video' and segmentation 'DocumentVisualSegmentationStrategy'",
            "pplx_page needs model_config.bands, one of [1, 2, 4, 8, 16, 32], got 5",
        ]

    def test_the_shipped_page_band_profile_passes(self, validator):
        from tests.fixtures.shipped_config import load_shipped_config

        found = {}
        for config_file in SHIPPED_CONFIG_FILES:
            profiles = load_shipped_config(config_file)["backend"]["profiles"]
            found[config_file.name] = {
                name: (
                    profile["model_config"],
                    validator._validate_page_bands(
                        BackendProfileConfig.from_dict(name, profile)
                    ),
                )
                for name, profile in profiles.items()
                if profile.get("model_loader") == "pplx_page"
            }

        assert found == {
            "config.json": {"document_pplx_page_mv": ({"bands": 8}, [])},
            "config.example.json": {},
        }


class TestVideoChunkFrames:
    """EmbeddingGemma 2 reads at most 32 frames of a chunk, at 1 fps."""

    @pytest.mark.parametrize(
        "params",
        (
            {"segment_duration": 30.0, "segment_overlap": 1.0},
            # A remainder under 2 s joins the chunk before it: just under 32 s.
            {"segment_duration": 31.0, "segment_overlap": 1.0},
            {"segment_duration": 32.0, "segment_overlap": 2.0},
            {"strategy": "windows", "segment_duration": 6.0, "segment_overlap": 1.0},
            {},
        ),
        ids=("30s", "31s", "32s-overlap-2", "6s-windows", "defaults"),
    )
    def test_chunks_within_the_frame_cap_pass(self, validator, params):
        assert validator._validate_video_chunk_frames(_omni_video_profile(params)) == []

    @pytest.mark.parametrize(
        ("params", "longest"),
        (
            ({"segment_duration": 33.0, "segment_overlap": 1.0}, "34"),
            ({"segment_duration": 32.0, "segment_overlap": 1.0}, "33"),
            ({"segment_duration": 31.5, "segment_overlap": 1.0}, "32.5"),
            ({"segment_duration": 40.0, "segment_overlap": 10.0}, "40"),
        ),
        ids=("33s", "32s", "31.5s", "40s"),
    )
    def test_a_chunk_past_the_frame_cap_is_refused(self, validator, params, longest):
        assert validator._validate_video_chunk_frames(_omni_video_profile(params)) == [
            f"segmentation can cut a chunk of up to {longest} s, and the embedder "
            "reads at most 32 frames of a chunk at 1 fps; the longest chunk must "
            "not exceed 32 s"
        ]

    def test_a_whole_video_as_one_chunk_is_refused(self, validator):
        assert validator._validate_video_chunk_frames(
            _omni_video_profile({"strategy": "global"})
        ) == [
            "segmentation strategy 'global' embeds a whole video as one chunk, "
            "and the embedder reads at most 32 frames of a chunk at 1 fps; use "
            "chunks of at most 32 s"
        ]

    def test_a_chunk_length_that_is_not_a_number_is_refused(self, validator):
        assert validator._validate_video_chunk_frames(
            _omni_video_profile({"segment_duration": "long", "segment_overlap": 1.0})
        ) == [
            "segmentation segment_duration and segment_overlap must be numbers, "
            "got 'long' and 1.0"
        ]

    def test_only_video_sent_to_the_embedder_is_held_to_the_cap(self, validator):
        long_chunks = {"segment_duration": 60.0, "segment_overlap": 1.0}
        audio_only = _omni_video_profile(long_chunks, modalities=("audio",))
        other_loader = _omni_video_profile(long_chunks)
        other_loader.model_loader = "colqwen"

        assert [
            validator._validate_video_chunk_frames(profile)
            for profile in (audio_only, other_loader)
        ] == [[], []]

    def test_full_validation_reports_the_chunk_length(self, validator, valid_profile):
        profile = _omni_video_profile(
            {"segment_duration": 33.0, "segment_overlap": 1.0}
        )
        profile.schema_name = valid_profile.schema_name

        assert [
            error
            for error in validator.validate_profile(profile, "acme:prod")
            if "frames" in error
        ] == [
            "segmentation can cut a chunk of up to 34 s, and the embedder reads "
            "at most 32 frames of a chunk at 1 fps; the longest chunk must not "
            "exceed 32 s"
        ]

    def test_every_shipped_profile_cuts_chunks_within_the_cap(self, validator):
        from tests.fixtures.shipped_config import load_shipped_config

        for config_file in SHIPPED_CONFIG_FILES[:2]:
            profiles = load_shipped_config(config_file)["backend"]["profiles"]
            held = {
                name: validator._validate_video_chunk_frames(
                    BackendProfileConfig.from_dict(name, profile)
                )
                for name, profile in profiles.items()
                if profile.get("model_loader") == "embeddinggemma2"
                and "video" in (profile.get("modalities") or [])
            }
            assert held == {
                "video_embeddinggemma2_sv_chunk_6s": [],
                "video_embeddinggemma2_sv_chunk_30s": [],
            }, config_file

    def test_the_bound_is_the_longest_chunk_the_segmenter_cuts(self):
        """Every duration from 1 s to 200 s in 0.1 s steps, for three shapes."""
        import logging

        from cogniverse_core.common.models.model_loaders import (
            longest_segment_seconds,
        )
        from cogniverse_runtime.ingestion.processors.single_vector_processor import (
            SingleVectorVideoProcessor,
        )

        observed = {}
        for duration, overlap in ((30.0, 1.0), (6.0, 1.0), (32.0, 2.0)):
            segmenter = SingleVectorVideoProcessor(
                logging.getLogger("test"),
                segment_duration=duration,
                segment_overlap=overlap,
            )
            longest = max(
                end - start
                for tenth in range(10, 2001)
                for start, end in segmenter._calculate_segment_boundaries(tenth / 10)
            )
            observed[(duration, overlap)] = (
                round(longest, 1),
                longest_segment_seconds(duration, overlap),
            )

        # A remainder of 1.9 s joins a chunk that has already stepped on.
        assert observed == {
            (30.0, 1.0): (30.9, 31.0),
            (6.0, 1.0): (6.9, 7.0),
            (32.0, 2.0): (32.0, 32.0),
        }


class TestUniquenessValidation:
    """Test profile uniqueness validation."""

    def test_unique_profile_name(
        self, validator: ProfileValidator, valid_profile: BackendProfileConfig
    ):
        """New profile with unique name should pass."""
        errors = validator._validate_uniqueness(valid_profile, tenant_id="test_tenant")
        assert errors == []

    def test_duplicate_profile_name(
        self, validator: ProfileValidator, valid_profile: BackendProfileConfig
    ):
        """New profile with duplicate name should fail."""
        validator.config_manager.add_backend_profile(
            valid_profile, tenant_id="test_tenant"
        )
        errors = validator._validate_uniqueness(valid_profile, tenant_id="test_tenant")
        assert errors == [
            f"Profile '{valid_profile.profile_name}' already exists for tenant "
            "'test_tenant'"
        ]

    def test_a_profile_another_manager_deleted_is_unique_despite_a_held_copy(
        self, validator: ProfileValidator, valid_profile: BackendProfileConfig
    ):
        """The check reads the store, not this manager's held copy: a profile
        another process deleted is free to create again at once."""
        held = validator.config_manager
        held.add_backend_profile(valid_profile, tenant_id="test_tenant")
        assert (
            held.get_backend_profile(
                valid_profile.profile_name, "test_tenant"
            ).to_dict()
            == valid_profile.to_dict()
        )
        other_process = ConfigManager(store=held.store)
        assert (
            other_process.delete_backend_profile(
                valid_profile.profile_name, tenant_id="test_tenant"
            )
            is True
        )
        # This manager still holds the deleted profile.
        assert (
            held.get_backend_profile(
                valid_profile.profile_name, "test_tenant"
            ).to_dict()
            == valid_profile.to_dict()
        )

        errors = validator._validate_uniqueness(valid_profile, tenant_id="test_tenant")

        assert errors == []


class TestUpdateFieldValidation:
    """Test update field validation."""

    def test_valid_update_fields(self, validator: ProfileValidator):
        """Mutable fields should be allowed in updates."""
        valid_updates = {
            "pipeline_config": {"keyframe_fps": 60.0},
            "strategies": {"segmentation": {"class": "FrameSegmentationStrategy"}},
            "description": "Updated description",
            "model_specific": {"param": "value"},
        }

        errors = validator.validate_update_fields(valid_updates)
        assert not errors

    def test_immutable_field_updates(self, validator: ProfileValidator):
        """Immutable fields should not be allowed in updates."""
        immutable_fields = [
            "schema_name",
            "embedding_model",
            "schema_config",
            "type",
            "model_loader",
        ]

        for field in immutable_fields:
            updates = {field: "new_value"}
            errors = validator.validate_update_fields(updates)
            assert errors, f"Field '{field}' should be immutable"
            assert any("cannot be updated" in err for err in errors)


class TestEmbeddingDimensionValidation:
    """Test embedding dimension validation."""

    def test_valid_embedding_dimension(
        self, validator: ProfileValidator, valid_profile: BackendProfileConfig
    ):
        """Valid embedding dimension should pass."""
        valid_profile.schema_config = {"embedding_dim": 128}
        errors = validator._validate_embedding_dimensions(valid_profile)
        assert not errors

    def test_missing_embedding_dimension(
        self, validator: ProfileValidator, valid_profile: BackendProfileConfig
    ):
        """Missing embedding dimension should be allowed (optional)."""
        valid_profile.schema_config = {}
        errors = validator._validate_embedding_dimensions(valid_profile)
        assert not errors

    def test_invalid_embedding_dimension_type(
        self, validator: ProfileValidator, valid_profile: BackendProfileConfig
    ):
        """Non-integer embedding dimension should fail."""
        valid_profile.schema_config = {"embedding_dim": "not_a_number"}
        errors = validator._validate_embedding_dimensions(valid_profile)
        assert errors
        assert any("Invalid embedding_dim" in err for err in errors)

    def test_out_of_range_embedding_dimension(
        self, validator: ProfileValidator, valid_profile: BackendProfileConfig
    ):
        """Out-of-range embedding dimension should fail."""
        test_cases = [0, -1, 100001]

        for dim in test_cases:
            valid_profile.schema_config = {"embedding_dim": dim}
            errors = validator._validate_embedding_dimensions(valid_profile)
            assert errors, f"Dimension {dim} should be out of range"
            assert any("out of reasonable range" in err for err in errors)


class TestFullProfileValidation:
    """Test end-to-end profile validation."""

    def test_valid_profile_passes_all_checks(
        self, validator: ProfileValidator, valid_profile: BackendProfileConfig
    ):
        """Fully valid profile should pass all validations."""
        with patch.object(validator, "_strategy_class_exists", return_value=True):
            errors = validator.validate_profile(
                profile=valid_profile,
                tenant_id="test_tenant",
                is_update=False,
            )
            assert not errors, f"Valid profile should pass, got errors: {errors}"

    def test_multiple_validation_errors_collected(self, validator: ProfileValidator):
        """Multiple validation errors should all be collected."""
        invalid_profile = BackendProfileConfig(
            profile_name="",  # Invalid: empty
            type="invalid_type",  # Invalid: not in allowed types
            description="Test",
            schema_name="nonexistent",  # Invalid: schema doesn't exist
            embedding_model="",  # Invalid: empty
            pipeline_config={},
            strategies={},
            embedding_type="invalid_type",  # Invalid: not in allowed types
            schema_config={},
            model_specific=None,
        )

        errors = validator.validate_profile(
            profile=invalid_profile,
            tenant_id="test_tenant",
            is_update=False,
        )

        # Should have multiple errors
        assert (
            len(errors) >= 4
        )  # At least: name, type, schema, embedding_model, embedding_type
        error_text = " ".join(errors)
        assert "Profile name" in error_text
        # The validator's own wording, not a substring any sibling error
        # ("Invalid embedding type", "Schema template not found") also matches.
        assert "Invalid profile type 'invalid_type'" in error_text
        assert "Schema template not found" in error_text
        assert "Embedding" in error_text

    def test_update_skips_uniqueness_check(
        self, validator: ProfileValidator, valid_profile: BackendProfileConfig
    ):
        """Update validation should skip uniqueness check."""
        validator.config_manager.add_backend_profile(
            valid_profile, tenant_id="test_tenant"
        )

        with patch.object(validator, "_strategy_class_exists", return_value=True):
            errors = validator.validate_profile(
                profile=valid_profile,
                tenant_id="test_tenant",
                is_update=True,  # Update mode
            )
            # Should pass even though profile "already exists"
            assert not errors


class TestStrategyClassExists:
    """Strategy classes resolve through the ``cogniverse.ingestion.strategies``
    entry-point group the runtime registers."""

    def test_registered_class_validates(self, validator: ProfileValidator):
        assert validator._strategy_class_exists("FrameSegmentationStrategy") is True
        assert validator._strategy_class_exists("CodeTextEmbeddingStrategy") is True
        assert (
            validator._validate_strategies(
                {
                    "segmentation": {
                        "class": "FrameSegmentationStrategy",
                        "params": {"fps": 1.0},
                    },
                    "embedding": {"class": "MultiVectorEmbeddingStrategy"},
                }
            )
            == []
        )

    def test_unknown_class_fails_naming_the_registered_ones(
        self, validator: ProfileValidator
    ):
        assert validator._strategy_class_exists("NonexistentStrategy") is False
        assert validator._validate_strategies(
            {"segmentation": {"class": "NonexistentStrategy"}}
        ) == [
            "Strategy class 'NonexistentStrategy' is not a registered ingestion "
            f"strategy. Registered: {REGISTERED_STRATEGIES}"
        ]

    def test_dotted_class_path_is_not_a_registered_class(
        self, validator: ProfileValidator
    ):
        """The strategy factory resolves a bare class name only, so a dotted
        path is rejected even when it names a real class."""
        dotted = "cogniverse_runtime.ingestion.strategies.FrameSegmentationStrategy"

        assert validator._strategy_class_exists(dotted) is False
        assert validator._validate_strategies({"segmentation": {"class": dotted}}) == [
            f"Strategy class '{dotted}' is not a registered ingestion "
            f"strategy. Registered: {REGISTERED_STRATEGIES}"
        ]


class TestUpdateValidatesStrategyValues:
    """validate_update_fields must reject a malformed strategies block, not
    only immutable-field changes."""

    def test_malformed_strategy_value_rejected_on_update(self, validator):
        errors = validator.validate_update_fields(
            {"strategies": {"transcription": "not-a-dict"}}
        )
        assert any("must be dict" in e for e in errors)

    def test_valid_strategy_update_passes(self, validator):
        errors = validator.validate_update_fields({"description": "new description"})
        assert errors == []


REPO_ROOT = Path(__file__).resolve().parents[3]


class TestRankingValidation:
    """``default_ranking`` and ``search_strategies`` name rank profiles of the
    profile's own schema."""

    @pytest.fixture
    def ranked_validator(self, config_manager: ConfigManager, tmp_path: Path):
        schema_dir = tmp_path / "ranked"
        schema_dir.mkdir()
        (schema_dir / "audio_test_schema.json").write_text(
            json.dumps(
                {
                    "name": "audio_test",
                    "document": {"fields": [{"name": "id", "type": "string"}]},
                    "rank_profiles": [
                        {"name": "default"},
                        {"name": "phased_semantic"},
                        {"name": "acoustic_similarity"},
                    ],
                }
            )
        )
        return ProfileValidator(
            config_manager=config_manager, schema_templates_dir=schema_dir
        )

    def _profile(self, **extra) -> BackendProfileConfig:
        return BackendProfileConfig(
            profile_name="audio_test",
            type="audio",
            schema_name="audio_test",
            extra_config=extra,
        )

    def test_declared_rankings_pass(self, ranked_validator: ProfileValidator):
        profile = self._profile(
            default_ranking="phased_semantic",
            search_strategies=["phased_semantic", "acoustic_similarity"],
        )
        assert ranked_validator._validate_rankings(profile) == []

    def test_a_missing_default_ranking_is_refused_when_the_schema_has_several(
        self, ranked_validator: ProfileValidator
    ):
        assert ranked_validator._validate_rankings(self._profile()) == [
            "default_ranking is required: schema 'audio_test' has several rank "
            "profiles: ['acoustic_similarity', 'default', 'phased_semantic']"
        ]

    def test_a_schema_with_one_rank_profile_needs_no_default_ranking(
        self, ranked_validator: ProfileValidator
    ):
        schema_file = ranked_validator.schema_templates_dir / "audio_test_schema.json"
        schema = json.loads(schema_file.read_text())
        schema["rank_profiles"] = [{"name": "default"}]
        schema_file.write_text(json.dumps(schema))

        assert ranked_validator._validate_rankings(self._profile()) == []

    def test_an_undeclared_default_ranking_is_refused(
        self, ranked_validator: ProfileValidator
    ):
        profile = self._profile(default_ranking="float_float")
        assert ranked_validator._validate_rankings(profile) == [
            "default_ranking 'float_float' is not a rank profile of schema "
            "'audio_test': ['acoustic_similarity', 'default', 'phased_semantic']"
        ]

    def test_an_undeclared_search_strategy_is_refused(
        self, ranked_validator: ProfileValidator
    ):
        profile = self._profile(
            default_ranking="phased_semantic",
            search_strategies=["phased_semantic", "bm25_only"],
        )
        assert ranked_validator._validate_rankings(profile) == [
            "search_strategies ['bm25_only'] are not rank profiles of schema "
            "'audio_test': ['acoustic_similarity', 'default', 'phased_semantic']"
        ]

    @pytest.mark.parametrize(
        "strategies",
        [["phased_semantic"], ["default", "default"], "phased_semantic", []],
    )
    def test_search_strategies_need_two_distinct_rank_profiles(
        self, ranked_validator: ProfileValidator, strategies
    ):
        profile = self._profile(
            default_ranking="phased_semantic", search_strategies=strategies
        )
        assert ranked_validator._validate_rankings(profile) == [
            "search_strategies must list two or more distinct rank profiles "
            f"(one is default_ranking), got {strategies!r}"
        ]

    def test_every_shipped_profile_names_rank_profiles_of_its_schema(
        self, config_manager: ConfigManager
    ):
        validator = ProfileValidator(
            config_manager=config_manager,
            schema_templates_dir=REPO_ROOT / "configs" / "schemas",
        )
        shipped = json.loads((REPO_ROOT / "configs" / "config.json").read_text())
        ranked = {
            name: BackendProfileConfig.from_dict(name, data)
            for name, data in shipped["backend"]["profiles"].items()
        }
        assert {
            name: (
                profile.extra_config.get("default_ranking"),
                profile.extra_config.get("search_strategies"),
            )
            for name, profile in ranked.items()
            if name not in COLPALI_PROFILES
        } == {
            "image_embeddinggemma2_sv": ("default", None),
            "audio_clap_semantic": ("acoustic_similarity", None),
            "audio_embeddinggemma2": ("acoustic_similarity", None),
            "document_text_semantic": ("hybrid_float_bm25", None),
            "document_embeddinggemma2_sv": ("default", None),
            "document_pplx_page_mv": ("default", None),
            "document_text_pplx": ("int8_int8", None),
            "document_text_embeddinggemma2_sv": ("hybrid_float_bm25", None),
            "audio_clap_embeddinggemma2": ("acoustic_similarity", None),
            "code_embeddinggemma2_sv": ("float_float", None),
            "lateon_mv": ("default", None),
            "video_embeddinggemma2_sv_chunk_6s": ("default", None),
            "video_embeddinggemma2_sv_chunk_30s": ("default", None),
            "code_lateon_mv": ("float_float", None),
            "wiki_semantic": ("hybrid", None),
        }
        assert {
            name: validator._validate_rankings(profile)
            for name, profile in ranked.items()
        } == {name: [] for name in ranked}

    @pytest.mark.colpali
    def test_the_colpali_profiles_rank_in_two_phases(self):
        shipped = json.loads(SHIPPED_CONFIG_PATH.read_text())["backend"]["profiles"]
        assert {
            name: shipped[name]["default_ranking"] for name in COLPALI_PROFILES
        } == {
            "video_colpali_smol500_mv_frame": "default",
            "image_colpali_mv": "phased",
            "document_visual_colpali": "phased",
            "video_colqwen_omni_mv_chunk_30s": "default",
        }
