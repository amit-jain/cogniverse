"""A real GLiClass uni-encoder model and tokenizer small enough to build in a test.

The weights are random and built from a config, so nothing is downloaded. The
config mirrors knowledgator/gliclass-v4-edge (uni-encoder over DeBERTa-v2,
MLP scorer, calibrator, prompt first) at toy sizes, and the tokenizer carries
GLiClass's three special tokens as single tokens, as the real one does.
"""

from __future__ import annotations

from pathlib import Path

SPECIAL = ["[PAD]", "[CLS]", "[SEP]", "[UNK]", "[MASK]"]
GLICLASS_TOKENS = ["<<LABEL>>", "<<SEP>>", "<<EXAMPLE>>"]
WORDS = (
    "which collection should be searched to find what this search is looking for ? "
    "search : videos recordings with motion over time showing actions and events "
    "photos images single still pictures audio sound music speech no "
    "documents pdfs scanned pages forms reports text tables "
    "man lifting a yellow t people shoveling wearing"
).split()


def tiny_gliclass_tokenizer():
    from tokenizers import Tokenizer, models, normalizers, pre_tokenizers, processors
    from transformers import PreTrainedTokenizerFast

    vocab = {token: i for i, token in enumerate(dict.fromkeys(SPECIAL + WORDS))}
    tokenizer = Tokenizer(models.WordLevel(vocab=vocab, unk_token="[UNK]"))
    tokenizer.normalizer = normalizers.Lowercase()
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]",
        special_tokens=[("[CLS]", vocab["[CLS]"]), ("[SEP]", vocab["[SEP]"])],
    )
    fast = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        unk_token="[UNK]",
        pad_token="[PAD]",
        cls_token="[CLS]",
        sep_token="[SEP]",
        mask_token="[MASK]",
    )
    fast.add_special_tokens({"additional_special_tokens": GLICLASS_TOKENS})
    return fast


def tiny_gliclass_config(tokenizer):
    from gliclass import GLiClassModelConfig
    from transformers import DebertaV2Config

    encoder = DebertaV2Config(
        vocab_size=len(tokenizer),
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=64,
        # A prompt holding every router label runs past 128 tokens.
        max_position_embeddings=256,
        relative_attention=True,
        position_buckets=16,
        pos_att_type=["p2c", "c2p"],
        pad_token_id=tokenizer.pad_token_id,
    )
    ids = tokenizer.convert_tokens_to_ids(GLICLASS_TOKENS)
    return GLiClassModelConfig(
        encoder_config=encoder,
        encoder_model="tiny-deberta-v2",
        class_token_index=ids[0],
        text_token_index=ids[1],
        example_token_index=ids[2],
        hidden_size=32,
        vocab_size=len(tokenizer),
        architecture_type="uni-encoder",
        prompt_first=True,
        scorer_type="mlp",
        scorer_mlp_hidden_size=32,
        scorer_num_heads=2,
        problem_type="multi_label_classification",
        use_calibrator=True,
        calibrator_hidden_size=16,
        calibrator_use_bias=True,
        dropout=0.3,
        pad_token_id=tokenizer.pad_token_id,
    )


def tiny_gliclass(path: Path, seed: int = 13) -> Path:
    """Save a tiny GLiClass checkpoint (config, weights, tokenizer) to ``path``."""
    import torch
    from gliclass import GLiClassModel

    torch.manual_seed(seed)
    tokenizer = tiny_gliclass_tokenizer()
    model = GLiClassModel(tiny_gliclass_config(tokenizer))
    path.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(path)
    tokenizer.save_pretrained(path)
    return path
