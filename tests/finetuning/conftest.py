"""
Pytest configuration for finetuning tests.

Handles test isolation for mocking issues with trl imports.
"""

import sys
from unittest.mock import patch

import pytest


@pytest.fixture(autouse=True, scope="function")
def isolate_transformers_imports():
    """
    Isolate transformers imports between tests to prevent mock pollution with trl.

    The trl library uses lazy imports that inspect transformers.TrainingArguments.__mro__.
    If TrainingArguments is mocked without proper spec, trl imports fail.
    This fixture ensures transformers modules are cleared between tests.
    """
    # Yield to run the test
    yield

    # After test: clear trl trainer modules that depend on transformers
    modules_to_clear = [
        "trl.trainer.sft_trainer",
        "trl.trainer.dpo_trainer",
        "trl.trainer",
    ]

    for module_name in modules_to_clear:
        if module_name in sys.modules:
            del sys.modules[module_name]

    # Also ensure no patches remain active
    patch.stopall()


@pytest.fixture(autouse=True)
def _default_telemetry_singleton():
    """Seed the global telemetry singleton with a default in-memory manager so
    these tests never trigger ``get_telemetry_manager()``'s
    ``create_default_config_manager()`` → ``VespaConfigStore`` fallback (which
    the project-wide dead-port default then fails). Reset after for isolation.
    """
    import cogniverse_foundation.telemetry.manager as telemetry_manager_module
    from cogniverse_foundation.telemetry.config import TelemetryConfig
    from cogniverse_foundation.telemetry.manager import TelemetryManager

    TelemetryManager.reset()
    telemetry_manager_module._telemetry_manager = TelemetryManager(TelemetryConfig())
    yield
    TelemetryManager.reset()


def _word_level_tokenizer():
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    vocab = {"[PAD]": 0, "[UNK]": 1, "[CLS]": 2, "[SEP]": 3, "[MASK]": 4}
    vocab.update({"hello": 5, "world": 6})
    tokenizer = Tokenizer(models.WordLevel(vocab=vocab, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    return PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        unk_token="[UNK]",
        pad_token="[PAD]",
        cls_token="[CLS]",
        sep_token="[SEP]",
        mask_token="[MASK]",
        eos_token="[SEP]",
    )


@pytest.fixture
def models_built_from_config(monkeypatch):
    """Serve the trainers' model loads from ``config.json`` with fresh weights.

    The session refuses in-process weight loads (``tests/fixtures/
    no_local_models.py``). These loaders build the real architecture a local
    checkpoint directory declares, so PEFT runs against the exact module tree
    a downloaded checkpoint of that architecture has, without loading weights.
    ``SentenceTransformer(path)`` becomes the same ``0``/``1`` module pair
    sentence-transformers assembles for a plain transformers checkpoint:
    ``models.Transformer`` followed by mean ``models.Pooling``.
    """
    from collections import OrderedDict

    import sentence_transformers
    import torch
    from sentence_transformers import models
    from transformers import AutoConfig, AutoModel, AutoModelForCausalLM

    def built_by(auto_cls):
        def from_pretrained(path, *args, config=None, **kwargs):
            return auto_cls.from_config(config or AutoConfig.from_pretrained(path))

        return staticmethod(from_pretrained)

    def sentence_transformer(path, *args, **kwargs):
        transformer = models.Transformer(str(path))
        pooling = models.Pooling(transformer.get_word_embedding_dimension(), "mean")
        return torch.nn.Sequential(OrderedDict([("0", transformer), ("1", pooling)]))

    monkeypatch.setattr(
        AutoModelForCausalLM, "from_pretrained", built_by(AutoModelForCausalLM)
    )
    monkeypatch.setattr(AutoModel, "from_pretrained", built_by(AutoModel))
    monkeypatch.setattr(
        sentence_transformers, "SentenceTransformer", sentence_transformer
    )


# The largest checkpoint a test may load in-process: the tiny checkpoints
# tests/utils/tiny_gliclass.py builds are well under it, a served model is not.
TINY_CHECKPOINT_MAX_BYTES = 10 * 1024 * 1024


@pytest.fixture
def gliclass_loaded_from_checkpoint(monkeypatch):
    """Serve ``GLiClassModel.from_pretrained(dir)`` for a tiny local checkpoint.

    The session refuses ``PreTrainedModel.from_pretrained``
    (``tests/fixtures/no_local_models.py``). This loader builds the
    architecture the directory's ``config.json`` declares in the dtype
    transformers would pick, and loads the directory's own
    ``model.safetensors`` into it. Without a ``dtype`` argument transformers
    uses ``"auto"``: the config's dtype, else the first floating weight's.
    A checkpoint over ``TINY_CHECKPOINT_MAX_BYTES`` is refused as the session
    refuses every other in-process load.
    """
    from pathlib import Path

    import torch
    from gliclass import GLiClassModel, GLiClassModelConfig
    from safetensors.torch import load_file

    from tests.fixtures.no_local_models import LocalModelLoadForbidden

    def from_pretrained(path, *args, dtype="auto", **kwargs):
        size = (Path(path) / "model.safetensors").stat().st_size
        if size > TINY_CHECKPOINT_MAX_BYTES:
            raise LocalModelLoadForbidden(
                f"GLiClassModel.from_pretrained({str(path)!r}) would load {size} "
                f"bytes of weights in-process; tests load only checkpoints of at "
                f"most {TINY_CHECKPOINT_MAX_BYTES} bytes "
                "(tests/utils/tiny_gliclass.py)"
            )
        config = GLiClassModelConfig.from_pretrained(path)
        weights = load_file(f"{path}/model.safetensors")
        if dtype == "auto":
            dtype = config.dtype or next(
                t.dtype for t in weights.values() if t.is_floating_point()
            )
        if isinstance(dtype, str):
            dtype = getattr(torch, dtype)
        model = GLiClassModel(config).to(dtype)
        model.load_state_dict(weights, strict=True)
        return model

    monkeypatch.setattr(GLiClassModel, "from_pretrained", staticmethod(from_pretrained))


@pytest.fixture
def one_step_lora_run():
    """Check a trainer output dir holds one optimizer step and a LoRA-only adapter.

    Returns the trl config the trainer persisted in ``training_args.bin``.
    """
    import json

    import torch
    from safetensors import safe_open

    run_files = [
        "README.md",
        "adapter_config.json",
        "adapter_model.safetensors",
        "checkpoint-1",
        "tokenizer.json",
        "tokenizer_config.json",
        "training_args.bin",
    ]
    lora_weight_keys = sorted(
        f"base_model.model.model.layers.0.self_attn.{proj}.lora_{ab}.weight"
        for proj in ("q_proj", "k_proj", "v_proj", "o_proj")
        for ab in ("A", "B")
    )

    def check(output_dir, base_model_dir):
        assert sorted(p.name for p in output_dir.iterdir()) == run_files
        trainer_state = json.loads(
            (output_dir / "checkpoint-1" / "trainer_state.json").read_text()
        )
        assert trainer_state["global_step"] == 1
        adapter_config = json.loads((output_dir / "adapter_config.json").read_text())
        assert adapter_config["base_model_name_or_path"] == str(base_model_dir)
        assert (adapter_config["r"], adapter_config["lora_alpha"]) == (8, 16)
        assert sorted(adapter_config["target_modules"]) == [
            "k_proj",
            "o_proj",
            "q_proj",
            "v_proj",
        ]
        with safe_open(output_dir / "adapter_model.safetensors", framework="pt") as f:
            assert sorted(f.keys()) == lora_weight_keys
        return torch.load(output_dir / "training_args.bin", weights_only=False)

    return check


def _tiny_checkpoint(tmp_path_factory, name, config):
    path = tmp_path_factory.mktemp(name)
    config.save_pretrained(path)
    _word_level_tokenizer().save_pretrained(path)
    return path


@pytest.fixture
def tiny_causal_lm_dir(tmp_path_factory, models_built_from_config):
    """A one-layer Llama checkpoint directory.

    Its attention projections are ``q_proj``/``k_proj``/``v_proj``/``o_proj``;
    a ``target_modules`` list naming anything else makes PEFT reject it.
    """
    from transformers import LlamaConfig

    config = LlamaConfig(
        vocab_size=7,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=32,
    )
    return _tiny_checkpoint(tmp_path_factory, "tiny_causal_lm", config)


@pytest.fixture
def tiny_gpt2_dir(tmp_path_factory, models_built_from_config):
    """A one-layer GPT-2 checkpoint directory.

    GPT-2 fuses its attention projections into ``c_attn``, so the trainers'
    default ``q_proj``/``k_proj``/``v_proj``/``o_proj`` targets match nothing.
    """
    from transformers import GPT2Config

    config = GPT2Config(vocab_size=7, n_embd=16, n_layer=1, n_head=2, n_positions=32)
    return _tiny_checkpoint(tmp_path_factory, "tiny_gpt2", config)


@pytest.fixture
def tiny_sentence_encoder_dir(tmp_path_factory, models_built_from_config):
    """A one-layer BERT checkpoint directory.

    Its attention projections are ``query``/``key``/``value``.
    """
    from transformers import BertConfig

    config = BertConfig(
        vocab_size=7,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        max_position_embeddings=32,
    )
    return _tiny_checkpoint(tmp_path_factory, "tiny_sentence_encoder", config)
