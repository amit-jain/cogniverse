"""A real ClapModel and ClapProcessor small enough to build in a unit test.

The weights are random and built from a config, so nothing is downloaded.
The feature extractor carries laion/clap-htsat-unfused's preprocessing
settings, so a clip reaches the model as one mel channel and both towers
return the served model's L2-normalized 512-dim projections.
"""

from __future__ import annotations


def tiny_clap():
    """Return ``(model, processor)`` in eval mode with a fixed seed."""
    import torch
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import (
        ClapAudioConfig,
        ClapConfig,
        ClapFeatureExtractor,
        ClapModel,
        ClapProcessor,
        ClapTextConfig,
        PreTrainedTokenizerFast,
    )

    text = ClapTextConfig(
        vocab_size=64,
        hidden_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=37,
        max_position_embeddings=64,
        projection_dim=512,
    )
    audio = ClapAudioConfig(
        window_size=8,
        num_mel_bins=64,
        spec_size=256,
        patch_size=4,
        patch_stride=4,
        patch_embeds_hidden_size=16,
        hidden_size=32,
        depths=[1, 1],
        num_attention_heads=[2, 2],
        projection_dim=512,
        enable_fusion=False,
    )
    torch.manual_seed(0)
    model = ClapModel(
        ClapConfig(
            text_config=text.to_dict(),
            audio_config=audio.to_dict(),
            projection_dim=512,
        )
    ).eval()

    vocab = {"<s>": 0, "<pad>": 1, "</s>": 2, "<unk>": 3}
    vocab.update({word: 4 + i for i, word in enumerate("rain on a tin roof".split())})
    word_level = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
    word_level.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=word_level,
        bos_token="<s>",
        eos_token="</s>",
        pad_token="<pad>",
        unk_token="<unk>",
    )
    feature_extractor = ClapFeatureExtractor(
        feature_size=64,
        sampling_rate=48000,
        hop_length=480,
        max_length_s=10,
        fft_window_size=1024,
        padding="repeatpad",
        truncation="rand_trunc",
        frequency_min=50,
        frequency_max=14000,
    )
    return model, ClapProcessor(
        feature_extractor=feature_extractor, tokenizer=tokenizer
    )
