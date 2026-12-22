"""
Pydantic Models for Profile Management API

Request/response models for backend profile CRUD operations.
"""

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

# Valid embedding types - must match ProfileValidator.VALID_EMBEDDING_TYPES
EmbeddingType = Literal["multi_vector", "single_vector"]


class ProfileCreateRequest(BaseModel):
    """Request model for creating a new backend profile."""

    profile_name: str = Field(
        ...,
        description="Unique profile identifier (alphanumeric, underscore, hyphen)",
        min_length=1,
        max_length=100,
    )
    tenant_id: str = Field(
        ...,
        description="Tenant identifier for multi-tenancy isolation (required)",
    )
    type: str = Field(
        default="video",
        description="Profile type (video, image, audio, document, code)",
    )
    description: str = Field(
        default="", description="Human-readable profile description"
    )
    schema_name: str = Field(
        ..., description="Base schema name (must have template in configs/schemas/)"
    )
    embedding_model: str = Field(
        ...,
        description="Embedding model identifier (e.g., 'google/embeddinggemma-2')",
    )
    pipeline_config: Dict[str, Any] = Field(
        default_factory=dict,
        description="Pipeline configuration (keyframe extraction, transcription, etc.)",
    )
    strategies: Dict[str, Any] = Field(
        default_factory=dict,
        description="Processing strategy configurations (segmentation, embedding, etc.)",
    )
    embedding_type: EmbeddingType = Field(
        ...,
        description="Embedding type (frame_based, video_chunks, direct_video_segment, single_vector)",
    )
    schema_config: Dict[str, Any] = Field(
        default_factory=dict,
        description="Schema metadata (dimensions, model_name, patches, etc.)",
    )
    model_specific: Optional[Dict[str, Any]] = Field(
        default=None, description="Model-specific parameters"
    )
    model_loader: str = Field(
        default="",
        description=(
            "Loader ingestion embeds with (colbert, colpali, colqwen, embeddinggemma2); "
            "required for the profile types whose content is embedded"
        ),
    )
    process_type: Optional[str] = Field(
        default=None,
        description=(
            "Ingestion processing type (direct_video, frame_based, "
            "video_chunks); inferred from the profile when unset"
        ),
    )
    extra_config: Dict[str, Any] = Field(
        default_factory=dict,
        description=(
            "Further profile keys stored beside the named fields, such as "
            "inference_services, model_config, result_granularity or "
            "semantic_model"
        ),
    )
    deploy_schema: bool = Field(
        default=False, description="Deploy schema to Vespa immediately after creation"
    )

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "profile_name": "custom_chunks_15s",
                "tenant_id": "acme",
                "type": "video",
                "description": "EmbeddingGemma 2 on 15-second chunks",
                "schema_name": "video_embeddinggemma2_sv_chunk_30s",
                "embedding_model": "google/embeddinggemma-2",
                "pipeline_config": {
                    "extract_keyframes": False,
                    "transcribe_audio": True,
                    "generate_descriptions": False,
                },
                "strategies": {
                    "segmentation": {
                        "class": "SingleVectorSegmentationStrategy",
                        "params": {
                            "strategy": "chunks",
                            "segment_duration": 15.0,
                            "segment_overlap": 1.0,
                        },
                    },
                    "embedding": {
                        "class": "SingleVectorEmbeddingStrategy",
                        "params": {},
                    },
                },
                "embedding_type": "single_vector",
                "model_loader": "embeddinggemma2",
                "extra_config": {
                    "default_ranking": "default",
                    "modalities": ["video"],
                    "inference_services": {"embedding": "vllm_omni_embed"},
                },
                "schema_config": {
                    "schema_name": "video_embeddinggemma2_sv_chunk_30s",
                    "model_name": "google/embeddinggemma-2",
                    "embedding_dim": 768,
                    "binary_dim": 96,
                },
                "deploy_schema": True,
            }
        }
    )


class ProfileCreateResponse(BaseModel):
    """Response model for profile creation."""

    profile_name: str = Field(..., description="Created profile name")
    tenant_id: str = Field(..., description="Tenant identifier")
    schema_deployed: bool = Field(..., description="Whether schema was deployed")
    tenant_schema_name: Optional[str] = Field(
        None, description="Tenant-specific schema name (if deployed)"
    )
    schema_deploy_error: Optional[str] = Field(
        None,
        description=(
            "Why a requested schema deploy did not complete; the profile is "
            "stored either way"
        ),
    )
    created_at: str = Field(..., description="Creation timestamp (ISO 8601)")
    version: int = Field(..., description="Config version number")


class ProfileSummary(BaseModel):
    """Summary information for a profile (used in list responses)."""

    profile_name: str = Field(..., description="Profile name")
    type: str = Field(..., description="Profile type")
    description: str = Field(..., description="Profile description")
    schema_name: str = Field(..., description="Base schema name")
    embedding_model: str = Field(..., description="Embedding model identifier")
    schema_deployed: bool = Field(..., description="Whether schema is deployed")
    created_at: str = Field(..., description="Creation timestamp (ISO 8601)")


class ProfileListResponse(BaseModel):
    """Response model for listing profiles."""

    profiles: List[ProfileSummary] = Field(..., description="List of profiles")
    total_count: int = Field(..., description="Total number of profiles")
    tenant_id: str = Field(..., description="Tenant identifier")


class ProfileDetail(BaseModel):
    """Detailed profile information (used in GET responses)."""

    profile_name: str
    tenant_id: str
    type: str
    description: str
    schema_name: str
    embedding_model: str
    pipeline_config: Dict[str, Any]
    strategies: Dict[str, Any]
    embedding_type: str
    schema_config: Dict[str, Any]
    model_specific: Optional[Dict[str, Any]] = None
    model_loader: str = Field(..., description="Loader ingestion embeds with")
    process_type: Optional[str] = Field(
        ..., description="Ingestion processing type; unset when inferred"
    )
    extra_config: Dict[str, Any] = Field(
        ..., description="Profile keys stored beside the named fields"
    )
    schema_deployed: bool = Field(..., description="Whether schema is deployed")
    tenant_schema_name: Optional[str] = Field(
        None, description="Tenant-specific schema name (if deployed)"
    )
    created_at: str = Field(..., description="Creation timestamp (ISO 8601)")
    version: int = Field(..., description="Config version number")


class ProfileTemplate(BaseModel):
    """A shipped profile a new one can start from."""

    profile_name: str = Field(..., description="Shipped profile name")
    config: Dict[str, Any] = Field(
        ..., description="The profile's configuration as ingestion reads it"
    )


class ProfileTemplateListResponse(BaseModel):
    """Response model for listing the shipped profiles."""

    tenant_id: str = Field(..., description="Tenant identifier")
    templates: List[ProfileTemplate] = Field(
        ..., description="Shipped profiles, by name"
    )
    profile_types: List[str] = Field(..., description="The types a profile may declare")
    embedding_types: List[str] = Field(
        ..., description="The embedding types a profile may declare"
    )
    model_loaders: List[str] = Field(
        ..., description="The model loaders ingestion embeds with"
    )
    process_types: List[str] = Field(
        ..., description="The process types a profile may name"
    )


class ProfileUpdateRequest(BaseModel):
    """Request model for updating a profile."""

    tenant_id: str = Field(..., description="Tenant identifier")
    pipeline_config: Optional[Dict[str, Any]] = Field(
        None, description="Updated pipeline configuration"
    )
    strategies: Optional[Dict[str, Any]] = Field(
        None, description="Updated strategy configurations"
    )
    description: Optional[str] = Field(None, description="Updated description")
    model_specific: Optional[Dict[str, Any]] = Field(
        None, description="Updated model-specific parameters"
    )

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "tenant_id": "acme",
                "pipeline_config": {"keyframe_fps": 30.0},
                "description": "Updated description",
            }
        }
    )


class ProfileUpdateResponse(BaseModel):
    """Response model for profile update."""

    profile_name: str = Field(..., description="Updated profile name")
    tenant_id: str = Field(..., description="Tenant identifier")
    updated_fields: List[str] = Field(..., description="List of updated field names")
    version: int = Field(..., description="New config version number")


class ProfileDeleteResponse(BaseModel):
    """Response model for profile deletion."""

    profile_name: str = Field(..., description="Deleted profile name")
    tenant_id: str = Field(..., description="Tenant identifier")
    schema_deleted: bool = Field(..., description="Whether schema was also deleted")
    deleted_at: str = Field(..., description="Deletion timestamp (ISO 8601)")


class SchemaDeploymentRequest(BaseModel):
    """Request model for schema deployment."""

    tenant_id: str = Field(..., description="Tenant identifier")
    force: bool = Field(
        default=False,
        description="Force redeployment even if schema already exists",
    )


class SchemaDeploymentResponse(BaseModel):
    """Response model for schema deployment."""

    profile_name: str = Field(..., description="Profile name")
    tenant_id: str = Field(..., description="Tenant identifier")
    schema_name: str = Field(..., description="Base schema name")
    tenant_schema_name: str = Field(..., description="Tenant-specific schema name")
    deployment_status: str = Field(
        ...,
        description="Deployment status (success, failed, already_deployed)",
    )
    deployed_at: str = Field(..., description="Deployment timestamp (ISO 8601)")
    error_message: Optional[str] = Field(
        None, description="Error message if deployment failed"
    )
