"""
Profile Validator

Validates backend profile configurations before creation/update.
Ensures schema templates exist, strategy classes are registered ingestion
strategies, and profile settings are consistent.
"""

import json
import logging
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any, List, Optional

from cogniverse_core.registries.ingestion_strategy_registry import (
    IngestionStrategyRegistry,
)

if TYPE_CHECKING:
    from cogniverse_foundation.config.manager import ConfigManager
    from cogniverse_foundation.config.unified_config import BackendProfileConfig

logger = logging.getLogger(__name__)

SHIPPED_CONFIG_PATH = Path(__file__).resolve().parents[4] / "configs" / "config.json"
_SEARCH_FILTER_FIELD = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
NO_SHIPPED_PROFILE_TYPES_ERROR = (
    "Profile type validation failed: no backend profile types are "
    "configured in configs/config.json backend.profiles"
)


class ProfileValidator:
    """Validates backend profile configurations."""

    # Valid embedding types — describes storage pattern only.
    # Model loading is driven by model_loader, not embedding_type.
    VALID_EMBEDDING_TYPES = [
        "multi_vector",
        "single_vector",
    ]

    def __init__(
        self,
        config_manager: "ConfigManager",
        schema_templates_dir: Optional[Path] = None,
    ):
        """
        Initialize ProfileValidator.

        Args:
            config_manager: ConfigManager instance for checking existing profiles
            schema_templates_dir: Directory containing schema template JSON files
                                 (defaults to configs/schemas/)
        """
        self.config_manager = config_manager
        self.schema_templates_dir = schema_templates_dir or Path("configs/schemas")
        (
            self._valid_profile_types,
            self._profile_type_source_error,
            self._model_loader_types,
        ) = self._load_valid_profile_types()
        self._valid_profile_type_set = frozenset(self._valid_profile_types)

    @property
    def profile_types(self) -> List[str]:
        """The profile types a profile may declare, in shipped order."""
        return list(self._valid_profile_types)

    @staticmethod
    def model_loaders() -> List[str]:
        """The model loaders ingestion embeds with, sorted."""
        from cogniverse_core.common.models.model_loaders import (
            EMBEDDING_MODEL_LOADERS,
        )

        return sorted(EMBEDDING_MODEL_LOADERS)

    def _load_valid_profile_types(
        self,
    ) -> tuple[list[str], Optional[str], frozenset[str]]:
        """Derive valid profile types from the shipped backend config, with
        the types every shipped profile of which names a ``model_loader``:
        content of those types is embedded at ingestion, so a profile of one
        without a loader cannot be ingested into."""
        try:
            json_config = json.loads(SHIPPED_CONFIG_PATH.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return [], NO_SHIPPED_PROFILE_TYPES_ERROR, frozenset()

        backend_config = json_config.get("backend")
        if not isinstance(backend_config, dict):
            return [], NO_SHIPPED_PROFILE_TYPES_ERROR, frozenset()

        profiles = backend_config.get("profiles")
        if not isinstance(profiles, dict) or not profiles:
            return [], NO_SHIPPED_PROFILE_TYPES_ERROR, frozenset()

        valid_profile_types: list[str] = []
        for profile_name, profile_config in profiles.items():
            if not isinstance(profile_config, dict):
                return (
                    [],
                    "Profile type validation failed: backend profile "
                    f"'{profile_name}' must be an object in "
                    "configs/config.json backend.profiles",
                    frozenset(),
                )

            profile_type = profile_config.get("type")
            if not isinstance(profile_type, str) or not profile_type.strip():
                return (
                    [],
                    "Profile type validation failed: backend profile "
                    f"'{profile_name}' must declare a non-empty string type in "
                    "configs/config.json backend.profiles",
                    frozenset(),
                )
            if profile_type != profile_type.strip():
                return (
                    [],
                    "Profile type validation failed: backend profile "
                    f"'{profile_name}' type contains surrounding whitespace in "
                    "configs/config.json backend.profiles",
                    frozenset(),
                )

            if profile_type not in valid_profile_types:
                valid_profile_types.append(profile_type)

        loaderless_types = {
            profile_config["type"]
            for profile_config in profiles.values()
            if not profile_config.get("model_loader")
        }
        model_loader_types = frozenset(valid_profile_types) - loaderless_types
        return valid_profile_types, None, model_loader_types

    def validate_profile(
        self, profile: "BackendProfileConfig", tenant_id: str, is_update: bool = False
    ) -> List[str]:
        """
        Validate a backend profile configuration.

        Args:
            profile: BackendProfileConfig to validate
            tenant_id: Tenant identifier
            is_update: Whether this is an update (skip uniqueness check)

        Returns:
            List of validation error messages (empty if valid)
        """
        errors = []

        if not is_update:
            errors.extend(self._validate_uniqueness(profile, tenant_id))

        errors.extend(self._validate_profile_name(profile.profile_name))
        errors.extend(self._validate_profile_type(profile.type))
        errors.extend(self._validate_schema_template(profile.schema_name))
        errors.extend(self._validate_embedding_model(profile.embedding_model))
        errors.extend(self._validate_embedding_type(profile.embedding_type))
        errors.extend(self._validate_model_loader(profile))
        errors.extend(self._validate_process_type(profile.process_type))
        errors.extend(self._validate_extra_config(profile.extra_config))
        errors.extend(self._validate_transcription_services(profile.extra_config))
        errors.extend(self._validate_strategies(profile.strategies))
        errors.extend(self._validate_description_service(profile))
        errors.extend(self._validate_video_chunk_frames(profile))
        errors.extend(self._validate_image_modality(profile))
        errors.extend(self._validate_page_bands(profile))
        errors.extend(self._validate_embedding_dimensions(profile))
        errors.extend(self._validate_rankings(profile))

        return errors

    def _validate_rankings(self, profile: "BackendProfileConfig") -> List[str]:
        """A profile whose schema has several rank profiles declares
        ``default_ranking``. It and every ``search_strategies`` entry name a
        rank profile of the schema; ``search_strategies`` lists two or more
        distinct ones (one is ``default_ranking``)."""
        extra = profile.extra_config
        schema_file = self.schema_templates_dir / f"{profile.schema_name}_schema.json"
        try:
            schema_json = json.loads(schema_file.read_text())
        except (OSError, json.JSONDecodeError):
            return []  # _validate_schema_template reports the template itself
        declared = {
            rank_profile.get("name")
            for rank_profile in schema_json.get(
                "rank_profiles", schema_json.get("rank-profiles", [])
            )
        }
        errors = []
        default_ranking = extra.get("default_ranking")
        if "default_ranking" not in extra and len(declared) > 1:
            errors.append(
                f"default_ranking is required: schema {profile.schema_name!r} "
                f"has several rank profiles: {sorted(declared)}"
            )
        if "default_ranking" in extra and default_ranking not in declared:
            errors.append(
                f"default_ranking {default_ranking!r} is not a rank profile of "
                f"schema {profile.schema_name!r}: {sorted(declared)}"
            )
        if "search_strategies" in extra:
            strategies = extra["search_strategies"]
            if (
                not isinstance(strategies, list)
                or len(strategies) < 2
                or len(set(map(str, strategies))) != len(strategies)
            ):
                errors.append(
                    "search_strategies must list two or more distinct rank "
                    f"profiles (one is default_ranking), got {strategies!r}"
                )
            else:
                unknown = [s for s in strategies if s not in declared]
                if unknown:
                    errors.append(
                        f"search_strategies {unknown} are not rank profiles of "
                        f"schema {profile.schema_name!r}: {sorted(declared)}"
                    )
        return errors

    def _validate_uniqueness(
        self, profile: "BackendProfileConfig", tenant_id: str
    ) -> List[str]:
        """Check if profile name is unique for tenant.

        Reads the tenant's backend config as the store holds it now, not the
        manager's held copy: a profile another process deleted moments ago
        must not refuse its re-creation here.
        """
        from cogniverse_core.common.tenant_utils import canonical_tenant_id
        from cogniverse_sdk.interfaces.config_store import ConfigScope

        errors = []

        stored = self.config_manager.store.get_config(
            tenant_id=canonical_tenant_id(tenant_id),
            scope=ConfigScope.BACKEND,
            service="backend",
            config_key="backend_config",
        )
        profiles = {} if stored is None else stored.config_value.get("profiles", {})
        if profile.profile_name in profiles:
            errors.append(
                f"Profile '{profile.profile_name}' already exists for tenant '{tenant_id}'"
            )

        return errors

    def _validate_profile_name(self, profile_name: str) -> List[str]:
        """Validate profile name format."""
        errors = []

        if not profile_name:
            errors.append("Profile name cannot be empty")
            return errors

        if not isinstance(profile_name, str):
            errors.append(f"Profile name must be string, got {type(profile_name)}")
            return errors

        if not profile_name.replace("_", "").replace("-", "").isalnum():
            errors.append(
                f"Invalid profile name '{profile_name}': "
                "only alphanumeric, underscore, and hyphen allowed"
            )

        if len(profile_name) > 100:
            errors.append(f"Profile name too long ({len(profile_name)} chars, max 100)")

        return errors

    def _validate_profile_type(self, profile_type: str) -> List[str]:
        """Validate profile type."""
        errors = []

        if self._profile_type_source_error:
            errors.append(self._profile_type_source_error)
            return errors

        if not profile_type:
            errors.append("Profile type is required")
            return errors

        if profile_type not in self._valid_profile_type_set:
            errors.append(
                f"Invalid profile type '{profile_type}'. "
                f"Must be one of: {self._valid_profile_types}"
            )

        return errors

    def _validate_schema_template(self, schema_name: str) -> List[str]:
        """Validate that schema template file exists."""
        errors = []

        if not schema_name:
            errors.append("Schema name is required")
            return errors

        # Check if schema template file exists
        schema_file = self.schema_templates_dir / f"{schema_name}_schema.json"

        if not schema_file.exists():
            errors.append(
                f"Schema template not found: {schema_file}. "
                "Create schema template in configs/schemas/ before creating profile."
            )
            return errors

        # Try to load and validate schema JSON
        try:
            with open(schema_file, "r") as f:
                schema_json = json.load(f)

            # Basic schema validation
            if "name" not in schema_json:
                errors.append(f"Schema template missing 'name' field: {schema_file}")

            if "document" not in schema_json:
                errors.append(
                    f"Schema template missing 'document' field: {schema_file}"
                )
            elif "fields" not in schema_json.get("document", {}):
                errors.append(
                    f"Schema template document missing 'fields': {schema_file}"
                )

        except json.JSONDecodeError as e:
            errors.append(f"Invalid JSON in schema template {schema_file}: {e}")
        except Exception as e:
            errors.append(f"Error loading schema template {schema_file}: {e}")

        return errors

    def _validate_embedding_model(self, embedding_model: str) -> List[str]:
        """Validate embedding model identifier."""
        errors = []

        if not embedding_model:
            errors.append("Embedding model is required")
            return errors

        if not isinstance(embedding_model, str):
            errors.append(
                f"Embedding model must be string, got {type(embedding_model)}"
            )
            return errors

        # Basic format check (allows "org/model" format like "TomoroAI/tomoro-colqwen3-embed-4b")
        if "/" not in embedding_model and "-" not in embedding_model:
            logger.warning(
                f"Embedding model '{embedding_model}' has unusual format. "
                "Expected format: 'org/model' or 'model-name'"
            )

        return errors

    def _validate_model_loader(self, profile: "BackendProfileConfig") -> List[str]:
        """The loader must be one ingestion embeds with, and is required for
        the types whose content is embedded."""
        from cogniverse_core.common.models.model_loaders import (
            EMBEDDING_MODEL_LOADERS,
        )

        if not profile.model_loader:
            if profile.type in self._model_loader_types:
                return [
                    f"Profile type '{profile.type}' requires a model_loader, "
                    f"one of: {sorted(EMBEDDING_MODEL_LOADERS)}"
                ]
            return []
        if profile.model_loader not in EMBEDDING_MODEL_LOADERS:
            return [
                f"Invalid model_loader '{profile.model_loader}'. "
                f"Must be one of: {sorted(EMBEDDING_MODEL_LOADERS)}"
            ]
        return []

    def _validate_process_type(self, process_type: Optional[str]) -> List[str]:
        """An unset process type lets ingestion infer it from the profile."""
        from cogniverse_foundation.config.unified_config import PROCESS_TYPES

        if process_type is None or process_type in PROCESS_TYPES:
            return []
        return [
            f"Invalid process_type '{process_type}'. "
            f"Must be one of: {list(PROCESS_TYPES)}"
        ]

    def _validate_extra_config(self, extra_config: dict) -> List[str]:
        """Extra keys sit beside the named fields in the stored profile, so
        one named like a field would overwrite it."""
        from cogniverse_foundation.config.unified_config import (
            BackendProfileConfig,
        )

        clashing = sorted(set(extra_config) & BackendProfileConfig._KNOWN_KEYS)
        if clashing:
            return [
                f"extra_config keys {clashing} are profile fields; "
                "set them as fields instead"
            ]
        return self._validate_search_filters(extra_config.get("search_filters"))

    @staticmethod
    def _validate_transcription_services(extra_config: dict) -> List[str]:
        """Remote transcription and the voice detector it asks are declared
        together."""
        from cogniverse_foundation.config.unified_config import (
            transcription_services_error,
        )

        services = extra_config.get("inference_services") or {}
        if not isinstance(services, dict):
            return [
                "inference_services must map a role to a service name, "
                f"got {type(services).__name__}"
            ]
        mismatch = transcription_services_error(
            services.get("transcription"), services.get("voice_detection")
        )
        return [mismatch] if mismatch else []

    @staticmethod
    def _validate_description_service(profile: "BackendProfileConfig") -> List[str]:
        """A profile that describes chunks names the vision chat service that
        writes the descriptions."""
        description = (profile.strategies or {}).get("description")
        if not isinstance(description, dict):
            return []
        if description.get("class") != "ChunkDescriptionStrategy":
            return []
        services = profile.extra_config.get("inference_services")
        named = services.get("description") if isinstance(services, dict) else None
        if named or (description.get("params") or {}).get("inference_service"):
            return []
        return [
            "description strategy 'ChunkDescriptionStrategy' needs the vision "
            "chat service that writes the descriptions: set "
            "inference_services.description"
        ]

    @staticmethod
    def _validate_search_filters(search_filters: Any) -> List[str]:
        """``search_filters`` maps a schema field to the one value every
        search through the profile holds it to."""
        if search_filters is None:
            return []
        if not isinstance(search_filters, dict):
            return [
                "search_filters must map a field to the value it holds, "
                f"got {type(search_filters).__name__}"
            ]
        errors = []
        for field_name, value in search_filters.items():
            if not isinstance(field_name, str) or not _SEARCH_FILTER_FIELD.match(
                field_name
            ):
                errors.append(
                    f"search_filters field {field_name!r} is not a schema field name"
                )
            elif isinstance(value, str) and value.strip():
                continue
            elif isinstance(value, (bool, int)):
                continue
            else:
                errors.append(
                    f"search_filters['{field_name}'] must be a non-empty string, "
                    f"an integer or a boolean, got {value!r}"
                )
        return errors

    def _validate_embedding_type(self, embedding_type: str) -> List[str]:
        """Validate embedding type."""
        errors = []

        if not embedding_type:
            errors.append("Embedding type is required")
            return errors

        if embedding_type not in self.VALID_EMBEDDING_TYPES:
            errors.append(
                f"Invalid embedding type '{embedding_type}'. "
                f"Must be one of: {self.VALID_EMBEDDING_TYPES}"
            )

        return errors

    def _validate_strategies(self, strategies: dict) -> List[str]:
        """Validate strategy configurations."""
        errors = []

        if not strategies:
            logger.warning("No strategies defined for profile")
            return errors

        for strategy_name, strategy_config in strategies.items():
            if not isinstance(strategy_config, dict):
                errors.append(
                    f"Strategy '{strategy_name}' config must be dict, "
                    f"got {type(strategy_config)}"
                )
                continue

            strategy_class = strategy_config.get("class")
            if not strategy_class:
                errors.append(
                    f"Strategy '{strategy_name}' missing 'class' field. "
                    "Each strategy must specify a class to use."
                )
                continue

            if not self._strategy_class_exists(strategy_class):
                registered = sorted(IngestionStrategyRegistry.list_available())
                errors.append(
                    f"Strategy class '{strategy_class}' is not a registered "
                    f"ingestion strategy. Registered: {registered}"
                )

        return errors

    @staticmethod
    def _validate_video_chunk_frames(profile: "BackendProfileConfig") -> List[str]:
        """A video chunk sent to EmbeddingGemma 2 holds no more frames than
        the server reads: it drops the rest without an error, so a longer
        chunk would be embedded from its opening frames alone."""
        from cogniverse_core.common.models.model_loaders import (
            OMNI_MAX_VIDEO_FRAMES,
            OMNI_VIDEO_FPS,
            SEGMENT_OVERLAP_SECONDS,
            SEGMENT_SECONDS,
            longest_segment_seconds,
        )

        modalities = profile.extra_config.get("modalities") or []
        if profile.model_loader != "embeddinggemma2" or "video" not in modalities:
            return []
        segmentation = (profile.strategies or {}).get("segmentation")
        if not isinstance(segmentation, dict):
            return []
        params = segmentation.get("params") or {}
        limit = OMNI_MAX_VIDEO_FRAMES / OMNI_VIDEO_FPS
        reads = (
            f"the embedder reads at most {OMNI_MAX_VIDEO_FRAMES} frames of a "
            f"chunk at {OMNI_VIDEO_FPS} fps"
        )
        if params.get("strategy", "chunks") == "global":
            return [
                f"segmentation strategy 'global' embeds a whole video as one "
                f"chunk, and {reads}; use chunks of at most {limit:g} s"
            ]
        try:
            longest = longest_segment_seconds(
                float(params.get("segment_duration", SEGMENT_SECONDS)),
                float(params.get("segment_overlap", SEGMENT_OVERLAP_SECONDS)),
            )
        except (TypeError, ValueError):
            return [
                "segmentation segment_duration and segment_overlap must be "
                f"numbers, got {params.get('segment_duration')!r} and "
                f"{params.get('segment_overlap')!r}"
            ]
        if longest > limit:
            return [
                f"segmentation can cut a chunk of up to {longest:g} s, and "
                f"{reads}; the longest chunk must not exceed {limit:g} s"
            ]
        return []

    @staticmethod
    def _validate_image_modality(profile: "BackendProfileConfig") -> List[str]:
        """A profile that sends EmbeddingGemma 2 images — an image profile, or
        a document profile whose segmentation renders pages — names the image
        modality; the embedder refuses an image for a profile that does not."""
        if profile.model_loader != "embeddinggemma2":
            return []
        segmentation = (profile.strategies.get("segmentation") or {}).get("class")
        if profile.type == "image":
            kind = "an image profile"
        elif (
            profile.type == "document"
            and segmentation == "DocumentVisualSegmentationStrategy"
        ):
            kind = "a document page profile"
        else:
            return []
        modalities = list(profile.extra_config.get("modalities") or [])
        if "image" in modalities:
            return []
        return [
            f"{kind} on embeddinggemma2 needs 'image' in modalities, got {modalities}"
        ]

    @staticmethod
    def _validate_page_bands(profile: "BackendProfileConfig") -> List[str]:
        """A pplx page profile is a document profile whose segmentation
        renders pages, and names how many bands each page is embedded as."""
        from cogniverse_core.common.models.model_loaders import (
            PPLX_PAGE_BAND_COUNTS,
            PPLX_PAGE_LOADER,
        )

        if profile.model_loader != PPLX_PAGE_LOADER:
            return []
        errors = []
        segmentation = (profile.strategies.get("segmentation") or {}).get("class")
        if (
            profile.type != "document"
            or segmentation != "DocumentVisualSegmentationStrategy"
        ):
            errors.append(
                f"{PPLX_PAGE_LOADER} embeds rendered document pages: the profile "
                "type must be 'document' and its segmentation "
                "DocumentVisualSegmentationStrategy, got type "
                f"{profile.type!r} and segmentation {segmentation!r}"
            )
        bands = (profile.extra_config.get("model_config") or {}).get("bands")
        if isinstance(bands, bool) or bands not in PPLX_PAGE_BAND_COUNTS:
            errors.append(
                f"{PPLX_PAGE_LOADER} needs model_config.bands, one of "
                f"{list(PPLX_PAGE_BAND_COUNTS)}, got {bands!r}"
            )
        return errors

    def _strategy_class_exists(self, class_name: str) -> bool:
        """Whether ``class_name`` is a registered ingestion strategy (the
        ``cogniverse.ingestion.strategies`` entry-point group)."""
        return IngestionStrategyRegistry.is_available(class_name)

    def _validate_embedding_dimensions(
        self, profile: "BackendProfileConfig"
    ) -> List[str]:
        """Validate embedding dimensions match schema."""
        errors = []

        embedding_dim = profile.schema_config.get("embedding_dim")
        if embedding_dim is None:
            # Not specified, skip validation
            return errors

        try:
            embedding_dim = int(embedding_dim)
        except (ValueError, TypeError):
            errors.append(
                f"Invalid embedding_dim in schema_config: {embedding_dim}. Must be integer."
            )
            return errors

        # Validate dimension is reasonable
        if embedding_dim < 1 or embedding_dim > 100000:
            errors.append(
                f"Embedding dimension {embedding_dim} out of reasonable range (1-100000)"
            )

        return errors

    def validate_update_fields(self, update_fields: dict) -> List[str]:
        """
        Validate fields for profile update.

        Schema-related fields cannot be updated (create new profile instead).

        Args:
            update_fields: Dictionary of fields to update

        Returns:
            List of validation errors
        """
        errors = []

        # Fields that cannot be updated
        immutable_fields = {
            "schema_name",
            "embedding_model",
            "schema_config",
            "type",
            "model_loader",
        }

        for field in immutable_fields:
            if field in update_fields:
                errors.append(
                    f"Field '{field}' cannot be updated. "
                    "Create a new profile instead for schema changes."
                )

        # Validate the VALUES of mutable fields too — otherwise an update can
        # write a malformed strategies block that create-time validation would
        # have rejected.
        if "strategies" in update_fields:
            errors.extend(self._validate_strategies(update_fields["strategies"]))

        return errors
