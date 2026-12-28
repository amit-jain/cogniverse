# Fine-Tuning Module

The `cogniverse-finetuning` package turns telemetry and approved synthetic
examples into supervised, preference, multi-turn, or embedding datasets; trains
locally or on Modal; publishes adapters; and records experiments through the
configured telemetry provider.

## Table of Contents

- [Overview](#overview)
- [Architecture](#architecture)
- [Package Structure](#package-structure)
- [Orchestration](#orchestration)
- [Dataset Extraction](#dataset-extraction)
- [Approved Synthetic Data](#approved-synthetic-data)
- [Training Backends](#training-backends)
- [Training Methods](#training-methods)
- [Adapter Registry and Storage](#adapter-registry-and-storage)
- [Usage](#usage)
- [Configuration](#configuration)
- [Phoenix Experiment Tracking](#phoenix-experiment-tracking)
- [Automatic Adapter Evaluation](#automatic-adapter-evaluation)
- [Validation Split and Early Stopping](#validation-split-and-early-stopping)
- [Error Messages and Troubleshooting](#error-messages-and-troubleshooting)
- [Integration with Other Modules](#integration-with-other-modules)
- [Dependencies](#dependencies)
- [Public Surface by Module](#public-surface-by-module)
- [References](#references)

## Overview

The package supports four training paths:

- single-turn supervised fine-tuning (SFT) from approved trace annotations and
  approved synthetic examples;
- Direct Preference Optimization (DPO) from canonical chosen/rejected annotation
  pairs;
- multi-turn SFT from session-grouped telemetry trajectories;
- embedding fine-tuning from search-result triplets.

For LLM training, `TrainingMethodSelector` recommends DPO when enough preference
pairs exist, otherwise SFT when enough approved examples exist. If neither
threshold is met, synthetic generation is optional, but every generated item
must pass through the approval workflow. High-confidence items may be
auto-approved by that workflow; lower-confidence items wait for a human decision.

With `use_lora=True` (the default), the local SFT, DPO and embedding trainers
attach LoRA adapters through PEFT. If PEFT cannot attach them to the selected
model (for example, no module matches `target_modules`), the trainer raises
`LoRAApplicationError` naming the base model and the targets, chained to the
PEFT error, before any training starts. Full-model fine-tuning happens only with
`use_lora=False`.

## Architecture

```mermaid
flowchart TD
    T[TelemetryProvider traces and annotations] --> A[Analyze available data]
    A -->|enough preference pairs| D[DPO dataset]
    A -->|enough approved examples| S[SFT dataset]
    A -.->|insufficient and generation enabled| G[SyntheticDataService]
    G --> W[Approval workflow]
    W -->|all required items auto-approved| R[Reload approved tenant dataset]
    W -->|items pending| P[SyntheticApprovalPending]
    P -.-> H[Human decision]
    H -.-> X[Re-run orchestration]
    X --> R
    R --> S
    T -.->|multi_turn enabled| M[Session trajectories]
    T -.->|embedding model| E[Search triplets]
    D --> B[TrainingBackend]
    S --> B
    M --> B
    E --> B
    B -->|backend is local| L[Local trainers]
    B -.->|backend is remote| O[ModalTrainingRunner]
    L --> C[Adapter files and metrics]
    O --> C
    C -.->|LLM evaluation enabled| Q[Held-out LLM evaluation]
    C -.->|publication enabled| K[Adapter registry and optional upload]
    C --> Z[Required experiment span]
    Q --> Y[Required evaluation span]
```

Solid edges are unconditional within a selected path. Dashed edges are selected
only by configuration or by the amount of available data. Remote training has
one implemented provider: Modal. Embedding training does not run
`AdapterEvaluator`; held-out evaluation is implemented for the three LLM paths.

## Package Structure

```text
libs/finetuning/
├── pyproject.toml
└── cogniverse_finetuning/
    ├── __init__.py
    ├── orchestrator.py
    ├── dataset/
    │   ├── __init__.py
    │   ├── embedding_extractor.py
    │   ├── formatters.py
    │   ├── method_selector.py
    │   ├── open_router_corpus.json
    │   ├── open_router_corpus.py
    │   ├── open_router_phrases.json
    │   ├── open_router_search_phrases.json
    │   ├── open_router_written.json
    │   ├── output_projection.py
    │   ├── preference_extractor.py
    │   ├── router_dataset.py
    │   ├── router_gate_questions.json
    │   ├── router_steps.py
    │   ├── router_steps_gate_questions.json
    │   ├── router_steps_written.json
    │   ├── router_wants.py
    │   ├── router_wants_gate_questions.json
    │   ├── router_wants_written.json
    │   ├── synthetic_reader.py
    │   ├── trace_converter.py
    │   └── utils.py
    ├── evaluation/
    │   ├── __init__.py
    │   ├── adapter_evaluator.py
    │   └── promotion.py
    └── training/
        ├── __init__.py
        ├── backend.py
        ├── classifier_trainer.py
        ├── dpo_trainer.py
        ├── embedding_finetuner.py
        ├── errors.py
        ├── modal_app.py
        ├── modal_runner.py
        └── sft_trainer.py
```

## Orchestration

### High-level API

`finetune` exposes the common path. Its implementation signature is:

```text
async finetune(
    telemetry_provider: TelemetryProvider,
    telemetry_manager: TelemetryManager,
    tenant_id: str,
    project: str,
    model_type: Literal["llm", "embedding"],
    agent_type: Optional[str] = None,
    modality: Optional[str] = None,
    base_model: str = "HuggingFaceTB/SmolLM-135M",
    backend: Literal["local", "remote"] = "local",
    backend_provider: str = "modal",
    epochs: int = 3,
    batch_size: int = 4,
    learning_rate: float = 0.0002,
    gpu: str = "A10",
    gpu_count: int = 1,
    cpu: int = 4,
    memory: int = 16384,
    timeout: int = 3600,
    multi_turn: bool = False,
    min_turns_per_session: int = 2,
    system_prompt: str = "You are a helpful assistant.",
    synthetic_service: Optional[any] = None,
    approval_agent: Optional[any] = None,
    evaluate_after_training: bool = True,
    test_set_size: int = 50,
    output_dir: str = "outputs/adapters",
) -> OrchestrationResult
```

`gpu` takes a Modal GPU identifier; see
[Remote Modal configuration](#remote-modal-configuration).

`FinetuningOrchestrator` provides the complete configuration surface:

```text
FinetuningOrchestrator(
    telemetry_provider: TelemetryProvider,
    telemetry_manager: TelemetryManager,
    synthetic_service: Optional[any] = None,
    approval_agent: Optional[any] = None,
    registry: Optional[any] = None,
)

async FinetuningOrchestrator.run(
    config: OrchestrationConfig,
) -> OrchestrationResult
```

The orchestrator:

1. loads and validates the tenant's approved synthetic dataset;
2. selects an LLM method, or selects the configured multi-turn/embedding path;
3. extracts and validates exact training records;
4. runs the local or Modal backend;
5. evaluates SFT, DPO, or multi-turn SFT when enabled;
6. exports evaluation and experiment spans to the `experiments` project;
7. optionally uploads and registers the adapter.

Evaluation export, experiment export, upload, and registry publication are
required finalization operations when configured. They are executed off the
event loop with a 300-second operation timeout and raise contextual errors rather
than returning a partially published success.

### Result and pending state

`OrchestrationResult` contains:

```text
model_type: Literal["llm", "embedding"]
training_method: Literal["sft", "dpo", "embedding", "sft_multi_turn"]
adapter_path: str
metrics: Dict
base_model: str
lora_config: Dict
used_synthetic: bool
synthetic_approval_count: Optional[int] = None
evaluation_result: Optional[Any] = None
adapter_id: Optional[str] = None
adapter_uri: Optional[str] = None
promotion: Optional[PromotionDecision] = None  # classifier runs
```

`SyntheticApprovalPending` carries `batch_id`, `approved_count`,
`pending_count`, and `agent_type`. Catch it only to present a recoverable
"approve and re-run" state; it is not a completed training result.

### Readiness and experiment helpers

```text
async analyze_dataset_status(
    telemetry_provider: TelemetryProvider,
    project: str,
    tenant_id: str,
    agent_type: Optional[str] = None,
    modality: Optional[str] = None,
    min_sft_examples: int = 50,
    min_dpo_pairs: int = 20,
) -> Dict[str, Any]

async list_experiments(
    telemetry_provider: TelemetryProvider,
    project: str,
    agent_type: Optional[str] = None,
    method: Optional[Literal["sft", "dpo", "embedding", "sft_multi_turn"]] = None,
    limit: int = 50,
) -> pandas.DataFrame

async get_experiment_details(
    telemetry_provider: TelemetryProvider,
    project: str,
    run_id: str,
) -> Dict[str, Any]

async compare_experiments(
    telemetry_provider: TelemetryProvider,
    project: str,
    run_ids: List[str],
) -> pandas.DataFrame
```

Use `project="experiments"` with the three experiment helpers. The `project`
argument to `finetune` and `analyze_dataset_status` remains the source telemetry
project, such as `cogniverse-tenant1`.

### Orchestrator module surface

The public definitions in `orchestrator.py` are
`validate_sft_dataset`, `validate_dpo_dataset`, `validate_embedding_dataset`,
`OrchestrationConfig`, `OrchestrationResult`, `SyntheticApprovalPending`,
`FinetuningOrchestrator`, `finetune`, `analyze_dataset_status`,
`list_experiments`, `get_experiment_details`, and `compare_experiments`.

## Dataset Extraction

### Method selection

`DataAnalysis` has the fields `total_spans`, `approved_count`, `rejected_count`,
`preference_pairs`, `needs_synthetic`, `recommended_method`, and `confidence`.
The public selector surface is:

```text
TrainingMethodSelector(
    synthetic_service: Optional[any] = None,
    approval_agent: Optional[HumanApprovalAgent] = None,
)

async TrainingMethodSelector.analyze_data(
    provider: TelemetryProvider,
    project: str,
    agent_type: Literal["routing", "profile_selection", "entity_extraction"],
    min_sft_examples: int = 50,
    min_dpo_pairs: int = 20,
    approved_synthetic: Optional[List[Dict[str, Any]]] = None,
) -> DataAnalysis

async TrainingMethodSelector.analyze_and_prepare(
    provider: TelemetryProvider,
    project: str,
    agent_type: Literal["routing", "profile_selection", "entity_extraction"],
    tenant_id: str,
    min_sft_examples: int = 50,
    min_dpo_pairs: int = 20,
    generate_synthetic: bool = True,
    approved_synthetic: Optional[List[Dict[str, Any]]] = None,
) -> tuple[DataAnalysis, Optional[any]]
```

The recommendation is DPO at `min_dpo_pairs`, otherwise SFT at
`min_sft_examples`, otherwise `insufficient`. Approved synthetic examples count
toward the SFT threshold, and duplicate canonical synthetic queries are rejected.

### Single-turn instructions

```text
InstructionExample(
    instruction: str,
    input: str,
    output: str,
    metadata: Dict[str, Any],
)

InstructionDataset(
    examples: List[InstructionExample],
    metadata: Dict[str, Any],
)

TraceToInstructionConverter(provider: TelemetryProvider)

async TraceToInstructionConverter.convert(
    project: str,
    agent_type: Literal["routing", "profile_selection", "entity_extraction"],
    min_annotations: int = 20,
    start_time: Optional[datetime] = None,
    end_time: Optional[datetime] = None,
    annotation_filter: Optional[str] = None,
) -> InstructionDataset
```

The converter selects matching agent spans, joins annotations through the
provider's public trace and annotation stores, keeps approved classifications,
and projects `output.value` into exact model-facing JSON. `InstructionDataset`
provides `to_dataframe()` and `save(path, format="jsonl" | "parquet")`.

```python
from cogniverse_finetuning.dataset.trace_converter import (
    TraceToInstructionConverter,
)
from cogniverse_foundation.telemetry.providers.base import TelemetryProvider


async def export_routing_instructions(
    provider: TelemetryProvider,
    project: str,
) -> None:
    converter = TraceToInstructionConverter(provider)
    dataset = await converter.convert(
        project=project,
        agent_type="routing",
        min_annotations=20,
    )
    dataset.save("routing-instructions.jsonl", format="jsonl")
```

### Router examples

`dataset/router_dataset.py` holds router training examples:
`RouterExample(query, label, source, group, style, origin)` with `source` one of
`real`, `annotated`, `generated`, `open`.

```text
async routed_examples(provider, project, labels, start_time=None, end_time=None) -> list[RouterExample]
group_split(examples, holdout_fraction, seed) -> tuple[list[RouterExample], list[RouterExample]]
router_training_split(reviewed, generated, opened, holdout_fraction, validation_fraction, seed) -> tuple[train, validation, holdout]
style_mix(examples) -> dict[str, dict[QueryStyle, int]]
read_router_gate(path=None) -> list[GateQuestion]
read_steps_gate(path=None) -> list[StepsGateQuestion]
read_wants_gate(path=None) -> list[WantsGateQuestion]
```

`routed_examples` reads `cogniverse.routing` spans and their `routing_annotation`
reviews: a review naming a `suggested_agent` labels the query with that agent's
source (`OrchestrationConfig.router_agent_sources`, the configuration's
searching agents by `retrieval_agent_sources`: each declares `retrieval` and
one modality); an approved review without one, with the source of the agent the
decision chose.
Unreviewed and undecided decisions, rejected ones without a suggestion,
decisions whose source the request fixed (`router_decision` `fixed`) and
labels outside `labels` give no example; store failures raise. `group_split`
holds out whole groups per label until each label's holdout reaches the
fraction; a label with one group stays in training. `router_training_split`
takes the holdout, then the validation set from what remains, as group splits
of the reviewed examples (of the generated ones when there are none, else of
the open ones); generated examples beside reviewed ones only train.

`read_router_gate` reads the gate questions a `__system__` run promotes on,
`GateQuestion(query, source)` in file order, from
`dataset/router_gate_questions.json` when `path` is None:
`{"questions": [{"source": ..., "query": ...}, ...]}`. The shipped file holds
20 questions per router source, phrased as users phrase searches and sharing
none with `tests/e2e/data/query_path/queries.json`. A file that cannot be
read, holds no questions, or has a question with other keys, a source
outside `ROUTER_SOURCES`, no text, or the text of an earlier one (ignoring
case and spacing) raises `ValueError` naming the file.

`read_steps_gate` reads the gate questions a steps adapter is promoted on the
same way, `StepsGateQuestion(query, steps)` from
`dataset/router_steps_gate_questions.json`:
`{"questions": [{"steps": "one" | "several", "query": ...}, ...]}`. The
shipped file holds 20 plain searches and 20 requests that need several steps,
sharing none with the realistic set or the recorded requests.
`read_wants_gate` reads a wants adapter's, `WantsGateQuestion(query, wants)`
from `dataset/router_wants_gate_questions.json`:
`{"questions": [{"wants": "answer" | "items", "query": ...}, ...]}`. The
shipped file holds 30 requests for an answer and 30 searches for items,
sharing none with the realistic set or the recorded wants and steps requests.

`dataset/router_steps.py` builds the examples of the steps question (does one
search answer a query, or does it need several steps):

```text
async write_router_steps(examples, writer, judge, several, two_part, seed) -> list[RouterExample]
save_written_steps(rows, path)
load_written_steps(path=None, manifest=None) -> list[RouterExample]
steps_examples(written, opened, seed) -> list[RouterExample]
```

`write_router_steps` asks `writer` (prompt in, text out) for `several`
several-steps requests, each about two open-corpus items of one source
(`several_steps_prompt`, whose task and form turn with the position), and
`two_part` searches for two items (`two_part_search_prompt`), which stay one
search. A several-steps request is kept only when `judge` answers
`steps_check_prompt` with `B`; an empty, many-line or repeated reply is
dropped; a writer or judge failure raises naming the item. Each kept request
is a `RouterExample` labelled `several` or `one` in its first item's group,
with origin `several:<group>` or `two_part:<group>`.
`dataset/router_steps_written.json` records the student LM's requests (1337
several-steps, 400 two-part); `load_written_steps` replays them and refuses a
row from a source outside the manifest, with another label, or whose origin
names the other kind. `steps_examples` returns the written requests followed
by one-search queries drawn from the open router corpus until both labels have
as many examples: the sources in turn, each shuffled from `seed`, skipping a
query a written request repeats (`draw_open_queries`); too few open queries
raise `ValueError`.

`dataset/router_wants.py` builds the examples of the wants question (does a
query ask for an answer, or describe items to find):

```text
async write_router_wants(examples, writer, judge, questions, two_questions, find_and_tell, seed) -> list[RouterExample]
save_written_wants(rows, path)
load_written_wants(path=None, manifest=None) -> list[RouterExample]
wants_examples(written, steps_written, opened, several_steps, open_questions, seed) -> list[RouterExample]
```

`write_router_wants` asks `writer` for `questions` questions about one
open-corpus item (`question_prompt`), `two_questions` questions about two
items (`two_question_prompt`) and `find_and_tell` requests that ask for an
item and to be told something about it (`find_and_tell_prompt`); each
prompt's form turns with the position. A request is kept only when `judge`
answers `wants_check_prompt` with `A`; an empty, many-line or repeated reply
is dropped; a writer or judge failure raises naming the item. Each kept
request is a `RouterExample` labelled `answer` in its first item's group,
with origin `question:<group>`, `two_question:<group>` or
`find_and_tell:<group>`. `dataset/router_wants_written.json` records the
student LM's requests (772 questions, 431 two-item questions, 428
find-and-tell); `load_written_wants` replays them and refuses a row from a
source outside the manifest, with another label, or whose origin names no
kind of written request. `wants_examples` returns the requests for an answer
(the written ones, `several_steps` of the recorded several-steps requests
shuffled from `seed`, and `open_questions` open-corpus queries phrased as
questions) followed by as many items to find (the recorded two-part searches,
then open-corpus queries not phrased as questions). Open queries are drawn by
`draw_open_queries`, a request another one repeats is taken once, and too
few several-steps requests or open queries raise `ValueError`.

`dataset/open_router_corpus.py` reads `open` examples from public datasets
listed in `dataset/open_router_corpus.json`. Each source names where its file
is published, either a Hugging Face dataset (`hf_id`) at a 40-hex commit
`revision` or a Zenodo record (`zenodo_record`, a published record's number),
and its text `license`, the index `label`,
one parquet, JSON, JSON Lines or CSV `file` (a JSON object keyed by item id,
the key read as column `key`; CSV cells read as text) and the file's `sha256`, the `group_field`, and `limit`,
`where` and `per_group` (at most that many rows of one group, the first in file
order) for which rows to take. A query source names the `text_field` holding query text and `per_row`
texts to take; when the field holds a list of records, `text_key` names the
key holding each record's text, and a record without a text there raises
naming the source and row. A content source names `item_fields`, mapping the generator's
item fields (`description`, `transcript`, `topic`) to a column or a list of
columns joined by newlines (a list cell joined by commas). With
`row_license_field`, a row is taken only when its own license (a Creative
Commons URL or id) is in `ALLOWED_LICENSES`; `attribution_field` credits each
row in its origin as ` by <value>`. A query source's `drop_words` are removed
from each text as whole words, case-insensitively and with any punctuation
around them (`query_text(source, text)`), for a word nearly every query of the
source carries: the `cosqa` code-search queries drop `python`. The `k8s_docs`
source takes one question per Kubernetes documentation page. The `qmsum_ami`
and `qmsum_icsi` wiki sources take the first three questions asked about each
AMI and ICSI meeting in QMSum (MIT; the meetings are CC BY 4.0); its
parliamentary committee meetings are left out. The manifest's
optional `phrases`, `written` and `search_phrases` name recorded query files, relative to the
manifest.
A fetched file whose sha256 differs from the pinned one is refused with both
digests, whichever `fetch` returned it; `file_sha256(path)` computes it.
`published_fetch`, the default `fetch`, downloads from the Hub at the pinned
revision, or from the Zenodo record (`ZENODO_FILE_URL`) into
`<cache_dir>/zenodo/<record>/<file>`, reusing a cached copy with the pinned
bytes; a Zenodo download lands under a partial name and replaces the file
only when complete, and an HTTP error or an unreachable Zenodo raises. The
request names its client as `cogniverse-finetuning/<package version>`
(`ZENODO_CLIENT`); Zenodo refuses the HTTP library's default name.

The query sources can be read from a mirror in object storage instead of
where they are published. `write_open_router_mirror(storage_uri)` uploads
each query source's file to `mirror_uri(storage_uri, source)` =
`<storage_uri>/<hf_id>/<revision>/<file>` (`<storage_uri>/zenodo/<record>/<file>`
for a Zenodo source) after checking it against its pin,
and reports each source as `uploaded`, or `present` when the mirrored bytes
already match; content sources are not mirrored. `mirror_fetch(storage_uri)`
is a `fetch` that downloads a source's file from there into
`<cache_dir>/mirror/...`, reusing a cached copy with the pinned bytes and
serializing downloads within the process. A missing object or an unreachable
store raises. `python -m cogniverse_finetuning.dataset.open_router_corpus --to
s3://<bucket>/<prefix>` runs the writer with the MinIO connection from
`MINIO_ENDPOINT`, `MINIO_ACCESS_KEY` and `MINIO_SECRET_KEY`.

```text
read_open_router_manifest(path=None) -> list[OpenRouterSource]
file_sha256(path) -> str
mirror_uri(storage_uri, source) -> str
mirror_fetch(storage_uri) -> Fetch
published_fetch(source, cache_dir) -> str
write_open_router_mirror(storage_uri, manifest=None, cache_dir="outputs/open_router_corpus", fetch=published_fetch) -> dict[str, str]
load_open_router_corpus(manifest=None, cache_dir="outputs/open_router_corpus", fetch=published_fetch) -> list[RouterExample]
open_router_phrase_items(examples, items_per_label) -> list[RouterExample]
async write_open_router_phrases(items, generator) -> list[RouterExample]
open_router_content_items(manifest=None, cache_dir="outputs/open_router_corpus", fetch=published_fetch) -> list[dict]
async write_open_router_queries(items, generator) -> list[RouterExample]
search_phrase_prompt(item, position) -> str
async write_open_router_search_phrases(items, writer) -> list[RouterExample]
save_recorded_router_queries(rows, path)
load_recorded_router_queries(path, manifest=None) -> list[RouterExample]
```

The manifest read refuses a source that names both or neither of a Hugging
Face dataset and a Zenodo record, names a Zenodo record other than by a
positive number, is unpinned, has no license, is
licensed outside `ALLOWED_LICENSES` (CC0, CC BY 3.0/4.0, MIT, Apache-2.0, and
C-UDA 1.0, whose Results, models trained on the data included, carry no
restriction), is labelled outside the router sources (`ROUTER_SOURCES`), names both or neither of `text_field`
and `item_fields`, names `text_key` without `text_field`, or maps an item
field outside the three. The load reads
only the query sources: the first `limit` taken rows, up to `per_row` texts
each, grouped by source and `group_field`, a query repeated within a label
kept once, `RuntimeError` naming the source when its file cannot be fetched;
then it appends the recorded `phrases`, `written` and `search_phrases`
queries. `write_open_router_search_phrases` asks `writer` (prompt in, text
out) for one 4 to 10 word search phrase per captioned video or image item,
the angle it leads with (action, framing, order of events, layout) turning
with the item's position; a writer failure or a phrase outside the word
range raises naming the item. The shipped file holds 300 clip and 300 photo
phrases written from `vatex` and `coco` rows past each source's `limit`.
`open_router_phrase_items` picks the first example of up to
`items_per_label` items per label, taking items in turn from each source of
the label; `write_open_router_phrases` has a `RouterQueryGenerator` write
queries for them and keeps the short phrases, each in its item's group; the
open datasets hold almost none. `open_router_content_items` turns each taken
row of the content sources into a generator item (`source_id`
`<source>:<group>`, the source's name and label as profile, the mapped
fields, the row's `origin`); `write_open_router_queries` keeps every query
kind the generator writes for them. `save_recorded_router_queries` records
either set; `load_recorded_router_queries` refuses a query whose group names
a source the manifest does not list. The shipped recordings
(`dataset/open_router_phrases.json`, `dataset/open_router_written.json`) were
written by the student LM; `scripts/record_open_router_queries.py phrases
--items-per-label N --api-base URL` and `... written --api-base URL`
re-record them, saving after every batch and skipping items already written.
The shipped manifest covers video (NExT-QA, VATEX), image (COCO Captions,
GQA), document (ViDoRe v3 and v2 English queries) and audio (FSD50K clips
under CC0 or CC BY, credited to their uploader; LibriTTS-R speaker
descriptions with transcripts; VoxPopuli English transcripts; and, as a query
source, the first 400 whole-clip sound captions of TACOS, Zenodo record
15379789, whose captions are CC BY 4.0 while its audio is not read).

### Preference pairs

```text
classify_preference_annotation(
    annotation_row: pandas.Series, agent_type: str
) -> Optional[str]

PreferencePair(
    prompt: str,
    chosen: str,
    rejected: str,
    metadata: Dict[str, Any],
)

PreferenceDataset(
    pairs: List[PreferencePair],
    metadata: Dict[str, Any],
)

PreferencePairExtractor(provider: TelemetryProvider)

async PreferencePairExtractor.extract(
    project: str,
    agent_type: Literal["routing", "profile_selection", "entity_extraction"],
    min_pairs: int = 10,
    start_time: Optional[datetime] = None,
    end_time: Optional[datetime] = None,
) -> PreferenceDataset
```

The agent's own review annotation (`review_annotation_name(agent_type)`, e.g.
`routing_annotation`) is read by its label alone: `correct`/`correct_routing`
approve, `wrong`/`wrong_routing` reject, `ambiguous`/`insufficient_info` give
none, and any other label raises `ValueError`; its score is the reviewer's
confidence. Any other annotation counts only when its label is an approval
status (`approved`/`auto_approved`/`rejected`), read with its 0/1 rating
(`PREFERENCE_CHOSEN_THRESHOLD`): a disagreeing pair and the pending statuses
give none. Online evaluator scores, relevance labels, another agent's reviews
and label-less scores are not verdicts.

Labels and numeric scores must agree when both exist. A usable span needs at
least one approved and one rejected annotation with canonical, different
responses; a pair whose chosen and rejected projections are identical is
discarded. `PreferenceDataset` also provides `to_dataframe()` and
`save(path, format="jsonl" | "parquet")`.

### Embedding triplets

```text
Triplet(
    anchor: str,
    positive: str,
    negative: str,
    modality: Literal["video", "image", "text"],
    metadata: Dict,
)

TripletExtractor(provider: TelemetryProvider)

async TripletExtractor.extract(
    project: str,
    modality: Literal["video", "image", "text"],
    strategy: Literal["top_k", "above_threshold", "random_sampling"] = "top_k",
    min_triplets: int = 100,
) -> List[Triplet]

TripletDataset(triplets: List[Triplet], modality: str)
```

`TripletExtractor.extract` returns a list of `Triplet`, not a `TripletDataset`.
It reads search spans, click/relevance annotations, validates result identities,
and mines negatives. It may return fewer than `min_triplets`; the orchestrator
enforces the configured minimum before training. `TripletDataset` is a separate
wrapper with `to_dict_list()` and `to_input_examples()`.

### Multi-turn trajectories

```text
ConversationTurn(
    turn_id: int,
    query: str,
    response: str,
    timestamp: datetime,
    span_id: str,
    metadata: Dict[str, Any] = {},
)

ConversationTrajectory(
    session_id: str,
    turns: List[ConversationTurn],
    session_outcome: Optional[str] = None,
    session_score: Optional[float] = None,
    metadata: Dict[str, Any] = {},
)

TrajectoryDataset(
    trajectories: List[ConversationTrajectory],
    metadata: Dict[str, Any] = {},
)

TraceToTrajectoryConverter(provider: TelemetryProvider)

async TraceToTrajectoryConverter.convert(
    project: str,
    agent_type: Literal["routing", "profile_selection", "entity_extraction"],
    min_turns_per_session: int = 2,
    require_session_annotation: bool = False,
    start_time: Optional[datetime] = None,
    end_time: Optional[datetime] = None,
) -> TrajectoryDataset
```

When `require_session_annotation=False`, sessions are included without querying
`session_evaluation` annotations and outcome/score remain `None`. When it is
`True`, unannotated sessions are skipped and the first session annotation
supplies outcome and score. Turns are sorted by start time and numbered from 1.
`ConversationTrajectory.to_dict()` and saved JSONL use this shape:

```json
{
  "session_id": "session-42",
  "num_turns": 2,
  "conversation": [
    {
      "turn": 1,
      "query": "Find the launch scene",
      "response": "The launch begins at 00:03:12",
      "timestamp": "2026-08-05T10:00:00+00:00",
      "span_id": "8f4c"
    },
    {
      "turn": 2,
      "query": "Show the preceding context",
      "response": "The countdown begins 20 seconds earlier",
      "timestamp": "2026-08-05T10:00:05+00:00",
      "span_id": "8f4d"
    }
  ],
  "session_outcome": null,
  "session_score": null,
  "project": "cogniverse-tenant1",
  "agent_type": "routing"
}
```

`TrajectoryDataset` provides `to_dataframe()` and
`save(path, format="jsonl" | "parquet")`.

### Canonical output projection

The public functions in `dataset/output_projection.py` are:

```text
canonical_output(agent_type, values, *, context) -> dict[str, Any]
canonical_output_json(agent_type, values, *, context) -> str
project_training_output(agent_type, source_values, *, context) -> str
parse_canonical_output(agent_type, output, *, context) -> dict[str, Any]
training_example_identity(agent_type, prompt, output) -> str
```

The exact model-facing objects are:

- routing: `{"recommended_agent": "..."}`;
- profile selection: `{"selected_profile": "..."}`;
- entity extraction: exactly `entities` and `relationships`, with exact nested
  entity and relationship keys.

Serialization is deterministic and compact. `training_example_identity` hashes
the agent type, prompt, and parsed canonical output so evaluation can exclude
training examples.

### Formatters and utilities

`InstructionFormatter` exposes `format_alpaca`, `format_alpaca_text`,
`format_sharegpt`, `format_chatml`, `format_dpo`, and
`format_trajectory_chatml`. Module helpers mirror the common paths:

```text
format_for_sft(examples, format="alpaca_text")
format_for_dpo(pairs)
format_trajectories_for_sft(
    trajectories,
    system_prompt="You are a helpful assistant.",
)
instruction_template(agent_type)
```

The orchestrator trains SFT with the combined `text` representation, DPO with
`prompt`/`chosen`/`rejected`, trajectories with ChatML text, and embeddings with
`anchor`/`positive`/`negative`.

`DatasetUtils` exposes `split_dataset`, `upload_to_hf_hub`, and `upload_to_s3`.
The module-level helpers are:

```text
prepare_dataset_splits(
    data,
    train_ratio=0.8,
    val_ratio=0.1,
    test_ratio=0.1,
    shuffle=True,
    seed=42,
) -> Dict[str, List[Dict]]

upload_splits_to_hf_hub(splits, repo_id, token=None)
```

`split_dataset` copies the input before optional seeded shuffling and accepts a
small floating-point tolerance around a total ratio of 1.0. Dataset S3 upload is
implemented directly with boto3; that is separate from adapter storage, whose
S3 backend is not implemented.

## Approved Synthetic Data

### Lifecycle

Synthetic generation is available only when a `SyntheticDataService` and
`HumanApprovalAgent` were supplied and `generate_synthetic=True`. The selector
requests exactly the missing count, requires unique canonical queries, creates a
stable item identity, and submits one `ApprovalBatch` through
`HumanApprovalAgent.submit_for_review`.

The workflow is mandatory; manual review is conditional:

- confidence at or above the approval agent's configured threshold becomes
  `AUTO_APPROVED`;
- lower confidence becomes `PENDING_REVIEW`;
- if pending items remain, the orchestrator raises `SyntheticApprovalPending`;
- after human decisions are persisted, re-running loads approved rows from
  `approved_synthetic_data-<tenant_id>`;
- only validated, approved rows are folded into SFT.

The current selector generates synthetic data for `routing`,
`profile_selection`, and `entity_extraction`. The canonical approval schema also
supports `query_enhancement`, but that agent type is not accepted by the current
fine-tuning orchestrator configuration.

```python
from cogniverse_agents.approval import HumanApprovalAgent
from cogniverse_core.approval import ApprovalBatch, ReviewItem


async def submit_routing_example(
    approval_agent: HumanApprovalAgent,
) -> ApprovalBatch:
    item = ReviewItem(
        item_id="synthetic_routing_example-1",
        data={
            "query": "Find the launch sequence",
            "chosen_agent": "video_search",
        },
        confidence=0.91,
        metadata={
            "agent_type": "routing",
            "optimizer": "routing",
            "synthetic": True,
            "purpose": "fine_tuning_data",
        },
    )
    batch = ApprovalBatch(
        batch_id="synthetic_routing_batch-1",
        items=[item],
        context={
            "purpose": "fine_tuning_data_generation",
            "tenant_id": "acme",
            "agent_type": "routing",
            "optimizer": "routing",
            "requested_count": 1,
        },
    )
    return await approval_agent.submit_for_review(batch)
```

### Approved record integrity

Every non-empty row is fully checked before filtering for the requested agent
type. The record must have `status="approved"`, a supported
`metadata.agent_type`, canonical timezone-aware review timestamps, and matching
signed content:

- `metadata.approval_record_json` is canonical, non-recursive JSON;
- `metadata.approval_record_sha256` matches that JSON;
- `metadata.approval_decision_sha256` matches the decision content and the value
  inside the canonical record;
- `metadata.approval_decision_timestamp`, `reviewed_at`, and the decision's own
  timestamp agree;
- the provider-visible record has no missing, unexpected, or mismatched values
  relative to the signed canonical record.

Malformed records raise with tenant, dataset, row, and item context. They are not
silently skipped, including malformed records belonging to another agent type.

### Training value schemas

All strings named below must be trimmed and non-empty unless explicitly allowed
to be empty.

| Agent type | Required values and invariants |
|---|---|
| `routing` | `query`; `chosen_agent`. |
| `profile_selection` | `query`; comma-separated `available_profiles` containing distinct non-empty names with no surrounding whitespace; `selected_profile` present in that list; `reasoning`; `query_intent`; `modality` in `audio`, `code`, `document`, `image`, `text`, `video`, or `wiki`; `complexity` in `simple`, `medium`, or `complex`. |
| `query_enhancement` | `query`; a different `enhanced_query`; `expansion_terms` and `synonyms` as native lists of trimmed non-empty strings; `context` as a trimmed string that may be empty; non-empty `reasoning`. |
| `entity_extraction` | `query`; a non-empty `entities` list; each entity has exactly trimmed non-empty `text` and `type`; entity texts are unique; `relationships` is a list; each relationship has exactly trimmed non-empty `source`, `target`, and `type`; both endpoints exist in `entities`; relationship triplets are unique. The ordered entity-type set is derived from `entities`. |

The synthetic reader surface is:

```text
load_approved_synthetic_examples(dataset_df, agent_type) -> List[Dict[str, Any]]
synthetic_examples_to_instruction(examples, agent_type) -> List[InstructionExample]
format_synthetic_sft(examples, agent_type) -> List[Dict[str, Any]]
```

Synthetic examples are converted through the same instruction template and
canonical output projection as trace-derived examples.

## Training Backends

```mermaid
classDiagram
    class TrainingBackend {
        <<abstract>>
        +train_sft(dataset, base_model, output_dir, config)
        +train_dpo(dataset, base_model, output_dir, config)
        +train_embedding(dataset, base_model, output_dir, config)
    }
    class LocalTrainingBackend
    class RemoteTrainingBackend
    class ModalTrainingRunner
    TrainingBackend <|-- LocalTrainingBackend
    TrainingBackend <|-- RemoteTrainingBackend
    RemoteTrainingBackend --> ModalTrainingRunner : provider modal only
```

### Backend contract

All three abstract methods and both implementations have the same shape:

```text
async train_sft(
    dataset: List[Dict],
    base_model: str,
    output_dir: str,
    config: Dict,
) -> TrainingJobResult

async train_dpo(
    dataset: List[Dict],
    base_model: str,
    output_dir: str,
    config: Dict,
) -> TrainingJobResult

async train_embedding(
    dataset: List[Dict],
    base_model: str,
    output_dir: str,
    config: Dict,
) -> TrainingJobResult
```

`TrainingJobConfig` fields are `gpu="A10"`, `gpu_count=1`, `cpu=4`,
`memory=16384`, and `timeout=3600`. `TrainingJobResult` fields are `job_id`,
`adapter_path`, `metrics`, and optional `logs_url`.

```text
LocalTrainingBackend(config: TrainingJobConfig)
RemoteTrainingBackend(
    config: TrainingJobConfig,
    provider: Literal["modal"] = "modal",
)
```

The remote backend rejects every provider other than `modal`.

`LocalTrainingBackend.train_classifier(dataset, validation, labels, base_model,
output_dir, config)` trains a GLiClass router adapter (see Classifier training); it exists
only on the local backend.

### Modal surface

`ModalJobConfig` has the same five fields and source defaults as
`TrainingJobConfig`. `ModalJobResult` has the same four result fields.

```text
ModalTrainingRunner(config: ModalJobConfig)

async ModalTrainingRunner.run_sft(
    dataset, base_model, output_dir, sft_config,
) -> ModalJobResult

async ModalTrainingRunner.run_dpo(
    dataset, base_model, output_dir, dpo_config,
) -> ModalJobResult

async ModalTrainingRunner.run_embedding(
    dataset, base_model, output_dir, embedding_config,
) -> ModalJobResult

train_sft_remote(dataset: list[dict], base_model: str, config: dict) -> dict
train_dpo_remote(dataset: list[dict], base_model: str, config: dict) -> dict
train_embedding_remote(dataset: list[dict], base_model: str, config: dict) -> dict
```

The runner invokes deployed Modal functions directly, receives a gzipped tar
archive as bytes, and extracts its `adapter/` directory under the requested local
output directory. Each Modal call writes to a unique temporary workspace.
The Modal image (`modal_app.IMAGE_PACKAGES`) pins every package to its
`uv.lock` version and builds the SFT and DPO trainers the same way as the local
trainers below. The SFT and DPO functions report `train_samples`, the number
of training rows.

Deploy the app with:

```bash
uv run modal deploy libs/finetuning/cogniverse_finetuning/training/modal_app.py
```

### Remote Modal configuration

As of 2026-12-24, Modal accepts `T4`, `L4`, `A10`, `L40S`, `A100`,
`A100-40GB`, `A100-80GB`, `RTX-PRO-6000`, `H100`, `H100!`, `H200`,
`B200`, `B200+`, and `B300`. Its multi-GPU syntax is `TYPE:N`. See
[Modal GPU acceleration](https://modal.com/docs/guide/gpu).

The default is `A10` in `OrchestrationConfig`, `TrainingJobConfig`,
`ModalJobConfig`, and the deployed function decorators.

GPU-only rates from [Modal pricing](https://modal.com/pricing) on 2026-12-24:

| GPU | Per second | Approximate per hour |
|---|---:|---:|
| T4 | $0.000150 | $0.54 |
| A10 | $0.000275 | $0.99 |
| A100 40 GB | $0.000608 | $2.19 |
| A100 80 GB | $0.000747 | $2.69 |
| H100 | $0.001192 | $4.29 |

CPU, memory, storage, region multipliers, and non-preemptible execution are
additional. Check the linked pricing page before budgeting because service rates
change independently of this package.

## Training Methods

### SFT

`SFTFinetuner(base_model: str, output_dir: str)` exposes
`async train(dataset: List[Dict], config: Dict) -> Dict`.
`SFTConfig` fields are:

```text
base_model: str
use_lora: bool = True
lora_r: int = 8
lora_alpha: int = 16
lora_dropout: float = 0.1
target_modules: List[str] = None
epochs: int = 3
batch_size: int = 4
gradient_accumulation_steps: int = 4
learning_rate: float = 0.0002
warmup_steps: int = 100
max_seq_length: int = 512
fp16: bool = True
dataset_text_field: str = "text"
format: str = "alpaca_text"
output_dir: str = "outputs/sft_adapters"
save_steps: int = 500
eval_steps: int = 500
logging_steps: int = 100
```

`SFTResult` contains `adapter_path`, `metrics`, `base_model`, and `lora_config`.
The active trainer API accepts a configuration dictionary and returns a
dictionary; the config/result dataclasses document the complete typed surface.

The trainer builds trl's `SFTConfig` from the dictionary: `max_seq_length`
becomes `max_length`, `dataset_text_field` is passed through, and `fp16` is the
only precision switch (`bf16=False`). The tokenizer is passed to `SFTTrainer`
as `processing_class`.

### DPO

`DPOFinetuner(base_model: str, output_dir: str)` exposes
`async train(dataset: List[Dict], config: Dict) -> Dict`.
`DPOConfig` fields are:

```text
base_model: str
use_lora: bool = True
lora_r: int = 8
lora_alpha: int = 16
lora_dropout: float = 0.1
target_modules: List[str] = None
beta: float = 0.1
epochs: int = 3
batch_size: int = 4
gradient_accumulation_steps: int = 4
learning_rate: float = 0.00005
warmup_steps: int = 100
max_seq_length: int = 512
fp16: bool = True
output_dir: str = "outputs/dpo_adapters"
save_steps: int = 500
eval_steps: int = 500
logging_steps: int = 100
```

`DPOResult` contains `adapter_path`, `metrics`, `base_model`, and `lora_config`.
DPO loads a trainable model and a frozen reference model. LoRA is applied only
to the trainable model.

The trainer builds trl's `DPOConfig` from the dictionary: `beta` is passed
through, `max_seq_length` becomes `max_length`, and `fp16` is the only
precision switch (`bf16=False`). The tokenizer is passed to `DPOTrainer` as
`processing_class`.

### Embedding training

`EmbeddingFinetuner(base_model: str, output_dir: str)` exposes
`async train(dataset: List[Dict], config: Dict) -> Dict`.
`EmbeddingTrainingConfig` fields are:

```text
base_model: str
use_lora: bool = True
lora_r: int = 8
lora_alpha: int = 16
lora_dropout: float = 0.1
target_modules: List[str] = None
epochs: int = 3
batch_size: int = 16
learning_rate: float = 0.00002
warmup_steps: int = 100
evaluation_steps: int = 500
save_steps: int = 1000
triplet_margin: float = 0.5
distance_metric: Literal["cosine", "euclidean", "manhattan"] = "cosine"
output_dir: str = "outputs/embedding_adapters"
```

`EmbeddingTrainingResult` contains `adapter_path`, `metrics`, `base_model`, and
`lora_config`. Training uses sentence-transformers triplet loss. The current
local implementation passes epochs and warmup steps into `SentenceTransformer.fit`;
the typed `learning_rate`, `evaluation_steps`, and `save_steps` values are not
forwarded by that implementation.

### Classifier training

`training/classifier_trainer.py` trains the GLiClass source router with peft
LoRA. `RouterLabels(instruction, criteria)` holds the instruction and each
label's criterion text in label order; `labels.subset(names)` keeps those
labels in that order and refuses a name it does not hold.

```text
ClassifierFinetuner(base_model: str, output_dir: str)
async train(examples: Sequence[RouterExample], labels: RouterLabels, config: Dict, validation: Sequence[RouterExample]) -> Dict
ClassifierFinetuner.predict(model_dir, adapter_dir, queries, labels, device="cpu") -> List[Dict[str, float]]
ClassifierFinetuner.predict_sets(model_dir, adapter_dir, queries, label_sets, labels, device="cpu") -> List[Dict[str, float]]
ClassifierFinetuner.load(model_dir, adapter_dir, device="cpu")
random_label_set(needed, labels, rng) -> tuple[str, ...]
holdout_label_sets(examples, labels, serving, seed) -> list[tuple[str, ...]]
```

Serving scores a tenant's sources, a subset of the labels, so training
scores the same way. With `serving_labels` in the config (a tenant's
sources), every batch and validation example is scored over those labels and
an example labelled outside them is refused. Without it each batch is scored
over `random_label_set`: the batch's labels and random others, in label
order, at least two, every size up to all labels equally likely; validation
examples get one such set each from `seed + 1` (`holdout_label_sets`).
Both score `SCORING_BATCH` (16) queries per forward pass.
`predict_sets` loads the model once and scores each query over its own label
set.

LoRA (`lora_r`, `lora_alpha`, `lora_dropout`) wraps every `query_proj`,
`key_proj`, `value_proj` and `dense` linear inside `encoder_model` (six per
DeBERTa layer); every module outside the encoder (text and class projectors,
scorer, calibrator) trains fully as `modules_to_save`, and the logit scale
keeps its pretrained value. The base model loads in float32 whatever dtype
its config declares. AdamW uses `learning_rate` for LoRA and
`head_learning_rate` for the heads; `epochs`, `batch_size`, `seed` and
`device` complete the config. A batch is scored as serving scores it:
`search: <query>` after the labels and instruction, cross-entropy over the
logits of the batch's label set (`batch_label_set`: the tenant's `serving_labels`, or without them a random
set holding the batch's labels and `always_labels`, the labels the router asks of every tenant, such as the step
question's `none`). Every epoch, and the starting weights as epoch 0, are scored
on `validation`; the saved adapter is the trained epoch with the highest
accuracy, then the lowest mean cross-entropy, then the earliest (epoch 0 only
when `epochs` is 0). An empty `validation`, a
validation label outside `labels`, or a validation group that also trains
raises `ValueError`. The adapter is saved under `<output_dir>/adapter` with
`router_labels.json`; `train` returns `adapter_path` and `metrics`
(`epochs` rows `{epoch, train_loss}`, `validation` rows
`{epoch, accuracy, loss}`, `best_epoch`, `wrapped_linears`,
`trainable_params`, `head_params`). Target
modules peft cannot attach raise `LoRAApplicationError`. `init_adapter_dir`
in the config continues a saved adapter instead of starting new LoRA weights;
its `lora_r`/`lora_alpha` and `router_labels.json` must match the run's, else
`ValueError`. Trainings and model
loads in one process take turns, because weight init and dropout draw from
torch's process-wide generator; `predict` and `load` block while a training
runs.

### Dataset validation

Before dispatch, the orchestrator requires a non-empty list and required keys:

- SFT: `text`;
- DPO: `prompt`, `chosen`, and `rejected`;
- embedding: `anchor`, `positive`, and `negative`.

These validators check presence, not value semantics. Canonical extraction and
approval validation provide the stronger content checks before formatting.

## Adapter Registry and Storage

Trained adapters are registered, uploaded and resolved through
`cogniverse_core.adapters`; its registry model, storage backends and
inference helpers are documented in [core](core.md#adapters-adapters).
With `adapter_storage_uri` set, a run uploads its adapter directory to
`<adapter_storage_uri>/<tenant_id>/<run directory>`, where the run directory
is the one the run created under `output_dir`
(`<method>_<agent or modality>_<timestamp>`), and registers that URI. An
adapter outside a run directory under `output_dir` raises `ValueError`. An adapter another
process trained, such as the active or shared router adapter a classifier run
scores, is read through `resolve_adapter_path(adapter.get_effective_uri(),
adapter_cache_dir)`; one that cannot be read raises `RuntimeError` naming the
adapter, tenant and URI.

When PEFT LoRA is active, `save_pretrained` uses safe serialization by default:

```text
adapter-directory/
├── adapter_config.json
├── adapter_model.safetensors
├── tokenizer.json
└── tokenizer_config.json
```

Tokenizer contents vary by model. A `use_lora=False` run writes model weights
such as `model.safetensors`; it is not a LoRA adapter artifact.

## Usage

### Local routing fine-tuning

```python
from cogniverse_finetuning import OrchestrationResult, finetune
from cogniverse_foundation.telemetry.manager import TelemetryManager
from cogniverse_foundation.telemetry.providers.base import TelemetryProvider


async def train_routing_adapter(
    provider: TelemetryProvider,
    manager: TelemetryManager,
) -> OrchestrationResult:
    return await finetune(
        telemetry_provider=provider,
        telemetry_manager=manager,
        tenant_id="acme",
        project="cogniverse-acme",
        model_type="llm",
        agent_type="routing",
        backend="local",
        base_model="HuggingFaceTB/SmolLM-135M",
        epochs=3,
        batch_size=4,
        learning_rate=0.0002,
    )
```

The provider and manager must already be configured for the tenant. The example
executes training and therefore requires sufficient annotated data or configured
synthetic and approval services.

### Remote routing fine-tuning

```python
from cogniverse_finetuning import OrchestrationResult, finetune
from cogniverse_foundation.telemetry.manager import TelemetryManager
from cogniverse_foundation.telemetry.providers.base import TelemetryProvider


async def train_routing_on_modal(
    provider: TelemetryProvider,
    manager: TelemetryManager,
) -> OrchestrationResult:
    return await finetune(
        telemetry_provider=provider,
        telemetry_manager=manager,
        tenant_id="acme",
        project="cogniverse-acme",
        model_type="llm",
        agent_type="routing",
        backend="remote",
        backend_provider="modal",
        gpu="A10",
        timeout=7200,
    )
```

### Direct orchestrator configuration

```python
from cogniverse_finetuning import (
    FinetuningOrchestrator,
    OrchestrationConfig,
    OrchestrationResult,
)
from cogniverse_foundation.telemetry.manager import TelemetryManager
from cogniverse_foundation.telemetry.providers.base import TelemetryProvider


async def train_embeddings(
    provider: TelemetryProvider,
    manager: TelemetryManager,
) -> OrchestrationResult:
    orchestrator = FinetuningOrchestrator(
        telemetry_provider=provider,
        telemetry_manager=manager,
    )
    config = OrchestrationConfig(
        tenant_id="acme",
        project="cogniverse-acme",
        model_type="embedding",
        modality="video",
        base_model="jinaai/jina-embeddings-v3",
        min_triplets=100,
        evaluate_after_training=False,
    )
    return await orchestrator.run(config)
```

Embedding evaluation must be handled by the retrieval evaluation stack; setting
`evaluate_after_training=True` does not invoke `AdapterEvaluator` on the
embedding path.

## Configuration

### OrchestrationConfig

| Group | Field | Type | Default |
|---|---|---|---|
| Identity | `tenant_id` | `str` | required |
| Identity | `project` | `str` | required |
| Model | `model_type` | `"llm" \| "embedding" \| "classifier"` | required |
| Model | `agent_type` | routing/profile selection/entity extraction/`gateway_router`/`gateway_steps`/`gateway_wants` or `None` | `None` |
| Model | `modality` | video/image/text or `None` | `None` |
| Model | `base_model` | `str` | `HuggingFaceTB/SmolLM-135M` |
| Threshold | `min_sft_examples` | `int` | `50` |
| Threshold | `min_dpo_pairs` | `int` | `20` |
| Threshold | `min_triplets` | `int` | `100` |
| Multi-turn | `multi_turn` | `bool` | `False` |
| Multi-turn | `min_turns_per_session` | `int` | `2` |
| Multi-turn | `system_prompt` | `str` | `You are a helpful assistant.` |
| Training | `epochs` | `int` | `3` |
| Training | `batch_size` | `int` | `4` |
| Training | `learning_rate` | `float` | `0.0002` |
| Training | `use_lora` | `bool` | `True` |
| Backend | `backend` | `"local" \| "remote"` | `local` |
| Backend | `backend_provider` | `str` | `modal` |
| Remote | `gpu` | `str` | `A10` |
| Remote | `gpu_count` | `int` | `1` |
| Remote | `cpu` | `int` | `4` |
| Remote | `memory` | `int` | `16384` MB |
| Remote | `timeout` | `int` | `3600` seconds |
| Synthetic | `generate_synthetic` | `bool` | `True` |
| Evaluation | `evaluate_after_training` | `bool` | `True` |
| Evaluation | `test_set_size` | `int` | `50` requested maximum |
| Registry | `enable_registry` | `bool` | `True` |
| Registry | `adapter_version` | `str` | `1.0.0` |
| Storage | `adapter_storage_uri` | `Optional[str]` | `None` |
| Storage | `hf_token` | `Optional[str]` | `None` |
| Storage | `adapter_cache_dir` | `str` | `outputs/adapter_cache` |
| Classifier | `min_router_examples` | `int` | `50` |
| Classifier | `router_holdout_fraction` | `float` | `0.2` |
| Classifier | `router_validation_fraction` | `float` | `0.15` |
| Classifier | `head_learning_rate` | `float` | `1e-5` |
| Classifier | `lora_r` / `lora_alpha` / `lora_dropout` | `int` / `int` / `float` | `16` / `32` / `0.05` |
| Classifier | `seed` | `int` | `13` |
| Classifier | `device` | `Optional[str]` | `None` (CUDA when available); a CUDA device torch cannot see raises before training; the device trained on is `metrics["device"]` |
| Classifier | `shared_adapter_id` | `Optional[str]` | `None` |
| Classifier | `router_sources` | `Optional[List[str]]` | `None`; a tenant run's sources (`served_sources`), two or more |
| Classifier | `open_corpus_manifest` | `Optional[str]` | `None` (the shipped manifest) |
| Classifier | `open_corpus_cache_dir` | `str` | `outputs/open_router_corpus` |
| Classifier | `open_corpus_uri` | `Optional[str]` | `None` (each source from where it is published) |
| Classifier | `router_gate_questions` | `Optional[str]` | `None` (the shipped gate questions) |
| Classifier | `steps_written` | `Optional[str]` | `None` (the shipped recorded steps requests); `gateway_steps` and `gateway_wants` runs |
| Classifier | `steps_gate_questions` | `Optional[str]` | `None` (the shipped steps gate questions); `gateway_steps` runs |
| Classifier | `wants_written` | `Optional[str]` | `None` (the shipped recorded wants requests); `gateway_wants` runs |
| Classifier | `wants_gate_questions` | `Optional[str]` | `None` (the shipped wants gate questions); `gateway_wants` runs |
| Classifier | `wants_several_steps` | `int` | `400` several-steps requests trained as requests for an answer; `gateway_wants` runs |
| Classifier | `wants_open_questions` | `int` | `400` open-corpus questions trained as requests for an answer; `gateway_wants` runs |
| Output | `output_dir` | `str` | `outputs/adapters` |

For `model_type="llm"`, `agent_type` is required. For
`model_type="embedding"`, `modality` is required. `multi_turn=True` bypasses
method selection and always uses the SFT backend.

### Router adapter path

`model_type="classifier"` trains a GLiClass router adapter:
`agent_type="gateway_router"` the source adapter, `"gateway_steps"` the steps
adapter and `"gateway_wants"` the wants adapter (below); any other agent
type, or `backend="remote"`, raises
`ValueError`. The source adapter carries every router label (`ROUTER_CRITERIA`). A
tenant run trains and scores over the tenant's `router_sources`
(`serving_labels`), and refuses fewer than two: a tenant with one source is
routed there without the router. A `__system__` run trains over random label
sets. With `shared_adapter_id`, the run starts from that adapter's
weights and scores the shared adapter in place of the bare base; the id must
name a `__system__`/`gateway_router` adapter, else `ValueError`, and lands in
`metrics["shared_adapter_id"]`. A `__system__` run trains the shared adapter
itself: it reads only `load_open_router_corpus(open_corpus_manifest,
open_corpus_cache_dir)`, from the mirror under `open_corpus_uri` when it is
set (`mirror_fetch`) and from where each source is published otherwise, requests no synthetic examples, takes its holdout
and validation set as group splits of the open examples, and refuses
`shared_adapter_id`. Before reading the corpus it reads the gate questions
(`read_router_gate(router_gate_questions)`), so an unreadable gate file fails
the run before training. After training it scores the candidate and what
serves today (the active adapter, else the base) on every gate question over
all router labels (`router_gate_predictions`), counts a question right when its
source is among the two top-ranked labels (`router_gate_right`), and a candidate that fails
`check_router_gate` is not promoted. A tenant run:

1. reads the tenant's reviewed routing decisions (`routed_examples`) and its
   approved generated router queries;
2. when the two together fall below `min_router_examples`, requests the
   shortfall from the `router_queries` generator through the approval
   workflow (batch id `synthetic_gateway_router_<hash>`); items still awaiting
   review raise `SyntheticApprovalPending`;
3. splits with `router_training_split`: `router_holdout_fraction` of the
   reviewed examples by group (of the generated ones when the tenant has no
   reviewed decisions) is the holdout, `router_validation_fraction` of the
   rest is the validation set that picks the best epoch, and the remainder
   plus every generated example trains; an empty holdout or validation set
   raises `ValueError`;
4. scores the base, the active `gateway_router` adapter and the candidate on
   that holdout, each query over its `holdout_label_sets` label set (the
   tenant's sources; random sets in a `__system__` run, from `seed + 2`), and
   calls `decide_promotion`, and calibrates the candidate's
   `router_thresholds` from its holdout probabilities;
5. registers the adapter (`model_type="classifier"`,
   `training_method="classifier_lora"`) and activates it only on `promote`.
   An activation failure raises `RuntimeError` naming the adapter and tenant.

A `gateway_steps` run trains the adapter that answers `STEPS_INSTRUCTION`
over the two `STEPS_CRITERIA` labels. Every tenant is served by
`__system__`'s, so a run for another tenant, or with `shared_adapter_id`,
raises `ValueError`. It reads the steps gate questions
(`read_steps_gate(steps_gate_questions)`) before anything else, then the open
router corpus as a `__system__` source run does and the recorded requests
(`load_written_steps(steps_written)`), and trains on
`steps_examples(written, opened, seed)`: `router_holdout_fraction` of them by
group is the holdout, `router_validation_fraction` of the rest picks the best
epoch, and a holdout or validation set missing a label raises `ValueError`. It
scores the base, the active `gateway_steps` adapter and the candidate on the
holdout (`decide_promotion`) and the candidate on the gate questions
(`check_label_gate` with `STEPS_GATE_MIN_RIGHT`); a candidate failing the
gate is not promoted. `metrics` holds `counts` (`several`, `two_part`,
`open`), `train_examples`, `validation_examples`, `holdout_examples`,
`promotion` and `steps_gate`. The adapter is registered and activated on
`promote` as a source adapter is.

A `gateway_wants` run trains the adapter that answers `WANTS_INSTRUCTION`
over the two `WANTS_CRITERIA` labels the same way, for `__system__` only. It
reads the wants gate questions (`read_wants_gate(wants_gate_questions)`),
the open router corpus, the recorded steps requests and the recorded wants
requests (`load_written_wants(wants_written)`), and trains on
`wants_examples(written, steps_written, opened, wants_several_steps,
wants_open_questions, seed)`. The candidate is checked on the gate questions
with `WANTS_GATE_MIN_RIGHT`. `metrics` holds `counts` (`find_and_tell`,
`question`, `several`, `two_part`, `two_question`, `open`) and `wants_gate`
beside the fields a steps run reports.

`OrchestrationResult.promotion` carries the decision. For a source run `metrics` adds
`counts` per source (`real`, `annotated`, `generated`, `open`),
`generated_requested`, `train_examples`, `validation_examples`,
`holdout_examples`, `style_mix`, `promotion`, `router_thresholds`,
`router_gate` (the `RouterGate` of a `__system__` run, `None` for a tenant
run), `router_sources` and `holdout_accuracy_by_source` (the candidate's
holdout accuracy per label the holdout holds) to the trainer's metrics; the registered adapter keeps them, so whatever serves the
adapter reads its thresholds from the registry.

### Practical starting values

| Path | Model example | Batch | Learning rate | Notes |
|---|---|---:|---:|---|
| Routing/profile/entity SFT | `HuggingFaceTB/SmolLM-135M` | 4 | 2e-4 | Default smoke-test scale. |
| Larger LLM SFT | `Qwen/Qwen2.5-3B` | 2-4 | 1e-4 to 2e-4 | Adjust accumulation for memory. |
| DPO | causal LM | 4 | 5e-5 | Uses a reference model and `beta=0.1` by trainer default. |
| Embedding | `jinaai/jina-embeddings-v3` | 16 | 2e-5 | Current local trainer does not forward its learning-rate field. |

These are starting points, not guarantees. Validate on held-out behavior and
inspect actual GPU memory usage.

## Phoenix Experiment Tracking

The package uses the configured `TelemetryManager`; it does not instantiate a
Phoenix client directly. Every completed training path exports an `EXPERIMENT`
span to the `experiments` project. LLM evaluation additionally exports an
`EVALUATION` span to that same project. A shared `experiment.run_id` joins the
experiment, evaluation, and registered adapter.

Experiment attributes include:

- agent type or modality, base model, method, backend, and provider;
- epochs, batch size, learning rate, LoRA enabled, rank, and alpha;
- available span/annotation/pair counts and formatted dataset size;
- synthetic usage and approved count;
- training and validation metrics exposed by the selected trainer;
- adapter output path;
- for a classifier run, `promotion.decision`, `promotion.candidate_accuracy`,
  `promotion.base_accuracy`, `promotion.active_accuracy` (absent when no
  adapter was active), `promotion.wins`, `promotion.losses`,
  `promotion.p_value` and, for a `__system__` run, `promotion.gate_passed`.

```python
from typing import Any

from cogniverse_finetuning.orchestrator import (
    compare_experiments,
    get_experiment_details,
    list_experiments,
)
from cogniverse_foundation.telemetry.providers.base import TelemetryProvider


async def read_experiment_records(
    provider: TelemetryProvider,
    run_id: str,
) -> dict[str, Any]:
    runs = await list_experiments(
        telemetry_provider=provider,
        project="experiments",
        agent_type="routing",
        method="sft",
        limit=20,
    )
    details = await get_experiment_details(
        telemetry_provider=provider,
        project="experiments",
        run_id=run_id,
    )
    comparison = await compare_experiments(
        telemetry_provider=provider,
        project="experiments",
        run_ids=[run_id],
    )
    return {"runs": runs, "details": details, "comparison": comparison}
```

Use the
helpers or the provider's trace store to query `experiments`.

## Automatic Adapter Evaluation

`AdapterEvaluator` compares a base causal LM and its PEFT adapter on canonical
held-out examples. It is invoked only for SFT, DPO, and multi-turn SFT when
`evaluate_after_training=True`.

```text
AdapterEvaluator(
    telemetry_provider: TelemetryProvider,
    agent_type: Literal["routing", "profile_selection", "entity_extraction"],
)

async AdapterEvaluator.evaluate(
    base_model: str,
    adapter_path: str,
    project: str,
    test_size: int = 50,
    exclude_identities: Optional[Set[str]] = None,
) -> ComparisonResult
```

`EvaluationMetrics` contains:

```text
accuracy: float
top_k_accuracy: float
avg_confidence: float
confidence_calibration: float
error_rate: float
hallucination_rate: float
avg_latency_ms: float
sample_count: int = 0
correctness: tuple[bool, ...] = ()
```

`ComparisonResult` contains base and adapter metrics plus
`accuracy_improvement`, `confidence_improvement`, `error_reduction`,
`latency_overhead`, `improvement_significant`, and `p_value`.

### Held-out set and scoring

The evaluator converts approved telemetry from the previous seven days,
excludes every `training_example_identity` supplied by the orchestrator, and
randomly selects up to `test_size` survivors. Consequently:

- `test_size` and exported `evaluation.test_size` are the requested maximum;
- `EvaluationMetrics.sample_count` is the actual number evaluated;
- zero held-out survivors raises instead of reporting training-set metrics.

The model generates three deterministic beam candidates. Accuracy checks the
first candidate; top-k accuracy checks all three. Invalid canonical JSON in the
first candidate counts as a hallucination. Confidence is derived from normalized
transition scores, and calibration is one minus mean absolute confidence error.

Routing requires the exact `recommended_agent`; profile selection requires the
exact `selected_profile`. Entity extraction computes a set-based entity and
relationship F1 internally, but the exported metric uses only the exact-set
correctness boolean; the F1 value is not included in `EvaluationMetrics`.

The paired base/adapter correctness tuples feed an exact two-sided McNemar test.
`improvement_significant` is `p_value < 0.05`. Any model load, generation,
projection, or evaluation failure propagates and prevents successful
finalization.

```python
from cogniverse_finetuning.evaluation import AdapterEvaluator, ComparisonResult
from cogniverse_foundation.telemetry.providers.base import TelemetryProvider


async def evaluate_routing_adapter(
    provider: TelemetryProvider,
    adapter_path: str,
) -> ComparisonResult:
    evaluator = AdapterEvaluator(provider, agent_type="routing")
    return await evaluator.evaluate(
        base_model="HuggingFaceTB/SmolLM-135M",
        adapter_path=adapter_path,
        project="cogniverse-acme",
        test_size=50,
        exclude_identities=set(),
    )
```

In production, pass the actual training identities; an empty set is suitable
only when the adapter's training set is known to be disjoint from the source
project.


### Promotion decision

`evaluation/promotion.py` decides whether a trained adapter replaces what
serves, from paired per-query correctness on one holdout and, for a shared
router, on the gate questions:

```text
decide_promotion(candidate, base, active, alpha=0.05, gate_passed=None) -> PromotionDecision(
    decision: Literal["promote", "keep", "reject"],
    candidate_accuracy, base_accuracy, active_accuracy, wins, losses, p_value,
    gate_passed,
)
```

`promote` when the candidate is more accurate than both the base and the active
adapter, beats the more accurate of them with a one-sided exact McNemar test
(p < `alpha`) and `gate_passed` is not `False`; `reject` when
it is less accurate than the base; otherwise `keep`. Sequences of different
lengths, or an empty holdout, raise `ValueError`.

```text
check_router_gate(sources, candidate, reference, reference_name, max_source_loss=2) -> RouterGate(
    passed, reference: Literal["active", "base"],
    by_source: {source: {"questions": n, <reference_name>: right, "candidate": right}},
)
```

`passed` when the candidate gets at least as many gate questions right as the
reference and no source more than `max_source_loss` fewer. `sources` is each
question's right source, `candidate`/`reference` whether each got it right;
`by_source` keeps question order. Sequences of different lengths, or no
questions, raise `ValueError`.

```text
check_label_gate(labels, candidate, min_right) -> LabelGate(
    passed,
    by_label: {label: {"questions": n, "candidate": right, "needed": n}},
)
```

`passed` when the candidate gets at least `min_right` of each label's gate
questions right: `STEPS_GATE_MIN_RIGHT` is 0.95 of the `one` questions and
0.9 of the `several` ones (19 and 18 of the shipped 20),
`WANTS_GATE_MIN_RIGHT` 0.9 of the `answer` questions and 0.95 of the `items`
ones (27 and 29 of the shipped 30), `needed` the whole number that share
rounds up to. Sequences of different lengths, no
questions, a label without a minimum, or a minimum without a question raise
`ValueError`.

```text
router_thresholds(predictions, labels, target=0.95) -> RouterThresholds(
    bind, top2_floor, holdout, bound, bound_right, top2, top2_right,
)
```

From a router adapter's probabilities and right labels on the gate questions
when the run has them, else on its holdout (`holdout` counts those queries):
`bind` is the
lowest top probability at which the holdout queries at or above it are at
least `target` right; among the queries below `bind`, `top2_floor` is the
lowest second probability at which the right label is among the top two for
at least `target` of them. Queries tied at one probability are admitted
together; a threshold no set of queries reaches is `None`. `bound`/`top2`
count the queries each threshold admits and `*_right` those it got right. An
empty or unpaired holdout raises `ValueError`.

## Validation Split and Early Stopping

Local SFT and DPO use no validation split for 100 or fewer records. For more
than 100, they preserve input order and split at `int(len(dataset) * 0.9)`:
the first 90% trains and the remainder validates.

With validation enabled, both trainers configure step evaluation, load the best
checkpoint by `eval_loss`, and add `EarlyStoppingCallback` with patience 3 and
threshold 0.0. `eval_steps` defaults to 500 and must remain compatible with the
save cadence required by Transformers when loading the best model.

Both trainers report `train_samples`, the number of rows passed to the
trainer (the 90% side when split). SFT metrics add `eval_loss`, `eval_samples`
(the validation row count), `val_examples`, and `used_validation_split=True`.
DPO additionally exposes `val_pairs`, `eval_reward_accuracy`, and
`eval_reward_margin`, read from the evaluation's log entry
(`eval_rewards/accuracies`, `eval_rewards/margins`). With no split, metrics
contain `used_validation_split=False`.

This automatic split is separate from `DatasetUtils.split_dataset`, which is a
general explicit train/validation/test utility. Modal SFT and DPO functions do
not implement the local 90/10 split or early-stopping callback.

## Error Messages and Troubleshooting

### Insufficient approved annotations or pairs

```text
Insufficient approved annotations: <actual> < <required>
Insufficient preference pairs: <actual> < <required>
```

Collect enough canonical annotations, lower the configured threshold only when
the data contract permits it, or configure the synthetic service and approval
agent. Do not treat `SyntheticApprovalPending` as a failure: resolve pending
items and re-run.

### Malformed approved synthetic dataset

```text
Malformed approved synthetic dataset for tenant=<tenant> agent_type=<agent> ...
```

Inspect the nested `input` record, signed canonical JSON/hashes, timestamps,
status, agent schema, and duplicate queries. The loader validates every row
before selecting the requested agent.

### Empty or malformed formatted dataset

```text
Cannot train with empty dataset. ...
Invalid SFT dataset at index ...
Invalid DPO dataset at index ...
Invalid embedding dataset at index ...
```

Trace the extractor and formatter that produced the list. Required-key checks
occur immediately before backend dispatch.

### Remote provider or GPU rejected

```text
Unsupported remote provider: <provider>
```

Only Modal is implemented. For a Modal GPU error, verify the deployed app and
runtime override use an identifier Modal lists.

### Adapter publication or telemetry export failed

Publication and required span exports fail loudly with tenant and run context.
Check the provider, adapter registry, destination URI, credentials, and the
300-second finalization timeout. A returned training artifact is not considered
fully finalized until these configured operations succeed.

### No held-out data

If every recent canonical example matches a training identity, evaluation
raises. Supply genuinely separate telemetry or disable automatic evaluation for
that run and evaluate through a purpose-built held-out dataset outside this
helper.

## Integration with Other Modules

- `cogniverse-foundation` supplies `TelemetryProvider`, `TelemetryManager`, trace,
  annotation, and dataset abstractions.
- `cogniverse-core` supplies tenant handling, approval interfaces, approved
  dataset naming, and exact synthetic training schemas.
- `cogniverse-agents` supplies `HumanApprovalAgent`, approval persistence, and
  signed approved-dataset validation.
- `cogniverse-synthetic` supplies `SyntheticDataService` and
  `SyntheticDataRequest`.
- The adapter registry persists metadata through its configured store and joins
  adapters to telemetry by `experiment_run_id`.

Related module guides:

- [Agents](agents.md)
- [Core](core.md)
- [Foundation](foundation.md)
- [Synthetic Data](synthetic.md)
- [Telemetry](telemetry.md)

## Dependencies

All entries below are direct package dependencies in `libs/finetuning/pyproject.toml`;
`sentence-transformers` and `modal` are not optional extras.

| Purpose | Dependencies |
|---|---|
| Cogniverse workspace | `cogniverse-core`, `cogniverse-agents`, `cogniverse-synthetic`, `cogniverse-foundation` |
| Model training | `peft==0.20.0`, `transformers==5.3.0`, `datasets==4.8.4`, `accelerate==1.13.0`, `trl==1.1.0`, `torch==2.8.0`, `scipy==1.17.1` |
| Embeddings | `sentence-transformers==5.3.0` |
| Classifier routers | `gliclass==0.1.22` |
| Experiment dependency | `mlflow==3.11.1` |
| Remote and storage | `modal==1.4.1`, `boto3==1.43.46`, `huggingface-hub>=0.28.0` |
| Data processing | `pandas==2.3.3`, `pyarrow==23.0.1` |

The package's operational experiment records use the telemetry provider and the
`experiments` project. MLflow remains a declared dependency but is not the
orchestrator's experiment-recording path.

vLLM is not a package dependency. Install and manage it in the inference
environment if the registry helpers feed a vLLM server.

## Public Surface by Module

This inventory names every public top-level definition in the package source.

| Module | Public definitions |
|---|---|
| `orchestrator` | `validate_sft_dataset`, `validate_dpo_dataset`, `validate_embedding_dataset`, `OrchestrationConfig`, `OrchestrationResult`, `SyntheticApprovalPending`, `FinetuningOrchestrator`, `finetune`, `analyze_dataset_status`, `list_experiments`, `get_experiment_details`, `compare_experiments`, `router_gate_predictions`, `router_gate_right` |
| `dataset.router_dataset` | `RouterExample`, `GateQuestion`, `StepsGateQuestion`, `WantsGateQuestion`, `routed_examples`, `group_split`, `router_training_split`, `style_mix`, `read_router_gate`, `read_steps_gate`, `read_wants_gate` |
| `dataset.router_steps` | `text_key`, `several_steps_prompt`, `two_part_search_prompt`, `steps_check_prompt`, `write_router_steps`, `save_written_steps`, `load_written_steps`, `draw_open_queries`, `steps_examples` |
| `dataset.router_wants` | `question_prompt`, `two_question_prompt`, `find_and_tell_prompt`, `wants_check_prompt`, `write_router_wants`, `save_written_wants`, `load_written_wants`, `wants_examples` |
| `dataset.open_router_corpus` | `OpenRouterSource`, `query_text`, `read_open_router_manifest`, `file_sha256`, `published_fetch`, `mirror_uri`, `mirror_fetch`, `write_open_router_mirror`, `load_open_router_corpus`, `open_router_content_items`, `write_open_router_queries`, `open_router_phrase_items`, `write_open_router_phrases`, `search_phrase_prompt`, `write_open_router_search_phrases`, `save_recorded_router_queries`, `load_recorded_router_queries`, `main` |
| `training.classifier_trainer` | `RouterLabels`, `random_label_set`, `batch_label_set`, `holdout_label_sets`, `ClassifierFinetuner` |
| `evaluation.promotion` | `PromotionDecision`, `decide_promotion`, `RouterGate`, `check_router_gate`, `LabelGate`, `check_label_gate`, `RouterThresholds`, `router_thresholds` |
| `dataset.embedding_extractor` | `Triplet`, `TripletExtractor`, `TripletDataset` |
| `dataset.formatters` | `InstructionFormatter`, `format_for_sft`, `format_for_dpo`, `format_trajectories_for_sft` |
| `dataset.method_selector` | `DataAnalysis`, `TrainingMethodSelector` |
| `dataset.output_projection` | `canonical_output`, `canonical_output_json`, `project_training_output`, `parse_canonical_output`, `training_example_identity` |
| `dataset.preference_extractor` | `classify_preference_annotation`, `PreferencePair`, `PreferenceDataset`, `PreferencePairExtractor` |
| `dataset.synthetic_reader` | `derive_entity_types`, `load_approved_synthetic_examples`, `synthetic_examples_to_instruction`, `format_synthetic_sft` |
| `dataset.trace_converter` | `instruction_template`, `InstructionExample`, `InstructionDataset`, `ConversationTurn`, `ConversationTrajectory`, `TrajectoryDataset`, `TraceToInstructionConverter`, `TraceToTrajectoryConverter` |
| `dataset.utils` | `DatasetUtils`, `prepare_dataset_splits`, `upload_splits_to_hf_hub` |
| `evaluation.adapter_evaluator` | `EvaluationMetrics`, `ComparisonResult`, `AdapterEvaluator` |
| `training.backend` | `TrainingJobConfig`, `TrainingJobResult`, `TrainingBackend`, `LocalTrainingBackend`, `RemoteTrainingBackend` |
| `training.dpo_trainer` | `DPOConfig`, `DPOResult`, `DPOFinetuner` |
| `training.embedding_finetuner` | `EmbeddingTrainingConfig`, `EmbeddingTrainingResult`, `EmbeddingFinetuner` |
| `training.errors` | `LoRAApplicationError` |
| `training.modal_app` | `train_sft_remote`, `train_dpo_remote`, `train_embedding_remote` |
| `training.modal_runner` | `ModalJobConfig`, `ModalJobResult`, `ModalTrainingRunner` |
| `training.sft_trainer` | `SFTConfig`, `SFTResult`, `SFTFinetuner` |

## References

### Papers

- [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685)
- [Direct Preference Optimization](https://arxiv.org/abs/2305.18290)

### Libraries and services

- [PEFT](https://huggingface.co/docs/peft/)
- [Transformers](https://huggingface.co/docs/transformers/)
- [TRL](https://huggingface.co/docs/trl/)
- [Sentence Transformers](https://www.sbert.net/)
- [Modal GPU documentation](https://modal.com/docs/guide/gpu)
- [Modal pricing](https://modal.com/pricing)

### Source entry points

- `libs/finetuning/cogniverse_finetuning/orchestrator.py`
- `libs/finetuning/cogniverse_finetuning/dataset/`
- `libs/finetuning/cogniverse_finetuning/training/`
- `libs/finetuning/cogniverse_finetuning/evaluation/`
- `libs/core/cogniverse_core/adapters/`
