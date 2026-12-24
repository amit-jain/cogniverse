# Ensemble Composition with Reciprocal Rank Fusion

## Overview

Ensemble composition allows the system to query multiple backend profiles (embedding models) in parallel and intelligently fuse their results using Reciprocal Rank Fusion (RRF). This approach leverages the complementary strengths of different embedding models to improve search quality, particularly on complex queries.

## Architecture

### Components

```mermaid
flowchart TB
    subgraph Agent["<span style='color:#000'><b>SearchAgent</b></span>"]
        Query["<span style='color:#000'>Query</span>"]
    end

    subgraph Single["<span style='color:#000'><b>Single Profile Mode</b></span>"]
        Encode["<span style='color:#000'>Encode</span>"]
        Search["<span style='color:#000'>Search</span>"]
        Results1["<span style='color:#000'>Results</span>"]
    end

    subgraph Ensemble["<span style='color:#000'><b>Ensemble Mode</b></span>"]
        P1["<span style='color:#000'>Profile 1<br/>ColQwen3 frames</span>"]
        P2["<span style='color:#000'>Profile 2<br/>EmbeddingGemma 2 chunks</span>"]
        P3["<span style='color:#000'>Profile 3<br/>ColQwen3 chunks</span>"]
    end

    RRF["<span style='color:#000'>RRF Fusion</span>"]
    Fused["<span style='color:#000'>Fused Results</span>"]

    Query --> Encode
    Encode --> Search
    Search --> Results1

    Query --> P1
    Query --> P2
    Query --> P3
    P1 --> RRF
    P2 --> RRF
    P3 --> RRF
    RRF --> Fused

    style Agent fill:#ce93d8,stroke:#7b1fa2,color:#000
    style Single fill:#90caf9,stroke:#1565c0,color:#000
    style Ensemble fill:#a5d6a7,stroke:#388e3c,color:#000

    style Query fill:#ba68c8,stroke:#7b1fa2,color:#000
    style Encode fill:#64b5f6,stroke:#1565c0,color:#000
    style Search fill:#64b5f6,stroke:#1565c0,color:#000
    style Results1 fill:#64b5f6,stroke:#1565c0,color:#000
    style P1 fill:#81c784,stroke:#388e3c,color:#000
    style P2 fill:#81c784,stroke:#388e3c,color:#000
    style P3 fill:#81c784,stroke:#388e3c,color:#000
    style RRF fill:#ffcc80,stroke:#ef6c00,color:#000
    style Fused fill:#a5d6a7,stroke:#388e3c,color:#000
```

## Reciprocal Rank Fusion (RRF)

### Algorithm

RRF is a simple yet effective rank aggregation method that combines rankings from multiple sources without requiring score calibration.

**Formula**:
```text
score(doc) = Σ_profiles (1 / (k + rank_in_profile))
```

Where:

- `doc`: Document/result being scored
- `k`: Constant (default: 60) - controls the weight of top-ranked documents
- `rank_in_profile`: Rank of document in a specific profile's results (0-indexed)

### Example

Given 3 profiles ranking a document differently (0-indexed):

- Profile 1 (ColQwen3 frames): rank = 1 (2nd position)
- Profile 2 (EmbeddingGemma 2): rank = 4 (5th position)
- Profile 3 (ColQwen3 chunks): rank = 0 (1st position)

```text
RRF score = 1/(60+1) + 1/(60+4) + 1/(60+0)
         = 1/61 + 1/64 + 1/60
         = 0.0164 + 0.0156 + 0.0167
         = 0.0487
```

### Properties

1. **Score Normalization**: Scores are bounded (0, 1/k), making them comparable across profiles
2. **Rank-Based**: Uses only rank information, not raw scores (handles score distribution differences)
3. **Top-Heavy**: Higher-ranked documents get disproportionately more weight
4. **Unsupervised**: No training required, works out-of-the-box

### Parameter k

The constant `k` controls the influence of ranking position:

- **Lower k** (e.g., 30): More weight to top-ranked documents, aggressive fusion
- **Higher k** (e.g., 100): More equal treatment across ranks, conservative fusion
- **Default k=60**

## Implementation

`SearchAgent` runs an ensemble when the requested `profiles` amount to more than one leg: one leg per profile, or one per rank profile a profile lists under `search_strategies`.

- **Encoding**: profiles with the same query encoder encode once (`SharedQueryEncoder`); legs run in a thread pool.
- **Fusion** (`_fuse_results_rrf`): a leg whose profile returns one result per source fuses on `source_id`, any other on `id`. Each fused hit carries `rrf_score`, `profile_ranks`, `profile_scores` and `num_profiles`.
- **Failures**: a leg that fails or passes its deadline is listed in `degraded_profiles` as `{profile, reason}` and the finished legs are fused. When every leg fails, the request fails.

## When to Use Ensemble

### Use Cases

**Ensemble is beneficial for**:

1. **Complex queries**: Multiple semantic aspects (e.g., "show me video of robots playing soccer in tournaments")
2. **Ambiguous queries**: Queries that could match multiple interpretations
3. **Multi-modal content**: Content with both visual and textual components
4. **Recall-critical tasks**: When missing relevant documents is costly

**Single profile is sufficient for**:

1. **Simple keyword queries**: Direct term matches (e.g., "cat videos")
2. **Latency-critical applications**: When <100ms difference matters
3. **High-confidence queries**: When one profile clearly dominates

### Automatic Selection

ProfileSelectionAgent can help select the best profile for a query:

```python
class ProfileSelectionSignature(dspy.Signature):
    """Select optimal backend profile based on query analysis"""

    query: str = dspy.InputField(desc="User query to analyze")
    available_profiles: str = dspy.InputField(
        desc="Comma-separated list of available profiles"
    )

    selected_profile: str = dspy.OutputField(desc="Best matching profile name")
    confidence: str = dspy.OutputField(desc="Confidence score 0.0-1.0")
    reasoning: str = dspy.OutputField(desc="Explanation for profile selection")
    query_intent: ProfileQueryIntent = dspy.OutputField(
        desc="Detected intent: multi_modal_search, video_search, image_search, text_search, audio_search, document_search, relationship_aware_search, ensemble_search, code_search, wiki_search"
    )
    modality: str = dspy.OutputField(
        desc="Target modality: audio, code, document, image, text, video, wiki"
    )
    complexity: Literal["simple", "medium", "complex"] = dspy.OutputField(
        desc="Query complexity: simple, medium, complex"
    )
```

Note: ProfileSelectionAgent currently selects a single profile. When the orchestrator chains `profile_selection_agent` ahead of `search_agent`, `_merge_enrichment()` wraps the winning `selected_profile` as a single-element `SearchInput.profiles` list (a single-profile override, not ensemble). For ensemble search, explicitly provide multiple profiles via the `profiles` parameter in SearchInput.

## Configuration

### Profile Configuration

Profiles are defined in `config.json`:

```json
{
  "backend": {
    "type": "vespa",
    "profiles": {
      "video_colpali_smol500_mv_frame": {
        "type": "video",
        "embedding_model": "TomoroAI/tomoro-colqwen3-embed-4b",
        "embedding_type": "multi_vector",
        "schema_config": {
          "embedding_dim": 320
        }
      },
      "video_embeddinggemma2_sv_chunk_6s": {
        "type": "video",
        "embedding_model": "google/embeddinggemma-2",
        "embedding_type": "single_vector",
        "schema_config": {
          "embedding_dim": 768
        }
      },
      "video_colqwen_omni_mv_chunk_30s": {
        "type": "video",
        "embedding_model": "TomoroAI/tomoro-colqwen3-embed-4b",
        "embedding_type": "multi_vector",
        "schema_config": {
          "embedding_dim": 320
        }
      }
    }
  }
}
```

### Ensemble Configuration

Ensemble search is configured via SearchInput parameters:

```python
from cogniverse_agents.search_agent import SearchInput

# Configure ensemble search
search_input = SearchInput(
    query="robots playing soccer",
    tenant_id="acme_corp",
    modality="video",
    profiles=["video_colpali_smol500_mv_frame", "video_embeddinggemma2_sv_chunk_6s"],
    top_k=10,
    rrf_k=60,  # RRF constant for fusion
)
```

## Best Practices

### 1. Profile Diversity

**Choose profiles with complementary strengths**:

- Good: ColQwen3 frame patches plus EmbeddingGemma 2 video-and-audio chunks
- Poor: two profiles with the same embedding model over the same content

### 2. Limit Ensemble Size

**Use 2-3 profiles maximum**:

- More profiles = diminishing returns
- Complexity increases: O(n_profiles × top_k) for RRF fusion
- Network overhead grows linearly

## Troubleshooting

### Low Quality Improvement

**Symptom**: Ensemble doesn't improve over single best profile

**Possible causes**:

1. Profiles too similar (high overlap)
2. Query too simple (single aspect)
3. RRF k value suboptimal

**Solutions**:

- Choose more diverse profiles
- Use single profile for simple queries
- Tune k parameter (try 30, 60, 100)

### High Latency

**Symptom**: Ensemble takes >1s

**Possible causes**:

1. Sequential execution (bug)
2. Slow profiles in ensemble
3. Network issues

**Solutions**:

- Check `degraded_profiles` for legs that timed out
- Remove slow profiles from ensemble

### No Result Overlap

**Symptom**: RRF produces sparse results (few documents ranked by multiple profiles)

**Possible causes**:

1. Profiles searching different indices
2. Profiles optimized for different modalities
3. Query mismatch

**Solutions**:

- Ensure all profiles search same content
- Check profile compatibility
- Log profile results for debugging

## Multi-Query Fusion

Multi-query fusion is a complementary technique to ensemble search. While **ensemble** varies the **profile** (embedding model) with a fixed query, **multi-query fusion** varies the **query** (LLM-written variants) against a single profile.

### Comparison

| | Ensemble (Multi-Profile) | Multi-Query Fusion |
|---|---|---|
| **What varies** | Profile (embedding model) | Query (rewritten variants) |
| **Entry path** | `_process_impl()` → `_search_ensemble()` | `_process_impl()` → `_search_multi_query_fusion()` |
| **Input** | `SearchInput.profiles` | `SearchInput.query_variants` (enrichment field) |
| **Fusion** | RRF across profiles | RRF across query variants |
| **Config** | `SearchInput.profiles` list | `SearchInput.rrf_k` + `SearchInput.query_variants` |

### How It Works

1. `OrchestratorAgent` forwards the `query_variants` a planned `QueryEnhancementAgent` step wrote onto the search step's input (`_merge_enrichment`)
2. Each variant is encoded and searched in parallel against the same profile
3. Results are fused with `_fuse_results_rrf()` (same algorithm as ensemble) on the profile's fusion field: `source_id` when the profile returns one result per source, so a video every variant finds adds up whichever segment each variant matched, `id` otherwise

### Configuration

Multi-query fusion has no dedicated config block. The RRF constant rides on the
request as `SearchInput.rrf_k` (default `60`) — the same field ensemble fusion
uses — and the orchestrator also reads it from `context.routing_metadata`
(`rrf_k`, default `60`). The variants themselves arrive on
`SearchInput.query_variants`.

The composable module's path selection is configured on the relationship router
(`dspy_relationship_router`):
- `entity_confidence_threshold` (default: 0.6) — GLiNER confidence threshold for Path A vs Path B
- `min_entities_for_fast_path` (default: 1) — minimum entities required for Path A

### Mutual Exclusivity

Ensemble and multi-query fusion use **disjoint activation conditions** — ensemble activates when `SearchInput.profiles` amounts to more than one leg; multi-query fusion activates when `SearchInput.query_variants` has more than one entry (populated by the orchestrator's `_merge_enrichment` from `QueryEnhancementAgent`). Both fields are present on `SearchInput` but only one drives execution per request.

---

## References

1. **RRF Original Paper**: Cormack, G. V., Clarke, C. L., & Buettcher, S. (2009). "Reciprocal rank fusion outperforms condorcet and individual rank learning methods." SIGIR.

2. **Multi-Vector Search**: Khattab, O., & Zaharia, M. (2020). "ColBERT: Efficient and Effective Passage Search via Contextualized Late Interaction over BERT." SIGIR.

3. **Ensemble Learning in IR**: Fox, E. A., & Shaw, J. A. (1994). "Combination of multiple searches." TREC.

## See Also

- [Multi-Agent Interactions](./multi-agent-interactions.md) - Overall architecture
- [Dynamic Profiles](./dynamic-profiles.md) - Profile management
- [Profile Management](../user/profile-management.md) - User documentation
