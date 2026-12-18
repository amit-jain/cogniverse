"""Unit tests for the embedding finetuner."""

from unittest.mock import AsyncMock, patch

import pytest

from cogniverse_finetuning.training.embedding_finetuner import EmbeddingFinetuner
from cogniverse_finetuning.training.errors import LoRAApplicationError


@pytest.mark.unit
class TestEmbeddingFinetuner:
    def test_init_with_base_model_and_output_dir(self):
        ft = EmbeddingFinetuner(
            base_model="jinaai/jina-embeddings-v3", output_dir="/tmp/output"
        )
        assert ft.base_model == "jinaai/jina-embeddings-v3"
        assert ft.output_dir == "/tmp/output"

    @pytest.mark.asyncio
    async def test_train_delegates_to_train_local(self):
        ft = EmbeddingFinetuner(base_model="m", output_dir="/tmp/output")
        dataset = [{"anchor": "a", "positive": "p", "negative": "n"}]
        config = {"epochs": 1, "triplet_margin": 0.5}

        with patch.object(ft, "_train_local", new_callable=AsyncMock) as mock_local:
            mock_local.return_value = {"adapter_path": "/tmp/adapter", "metrics": {}}
            result = await ft.train(dataset, config)

            mock_local.assert_called_once_with(dataset, config)
            assert result["adapter_path"] == "/tmp/adapter"

    @pytest.mark.asyncio
    async def test_lora_failure_raises_instead_of_full_finetuning(
        self, tiny_sentence_encoder_dir, tmp_path
    ):
        """BERT names its projections query/key/value; the default q_proj/v_proj
        targets match nothing, so the run fails rather than training in full."""
        output_dir = tmp_path / "adapter"
        ft = EmbeddingFinetuner(
            base_model=str(tiny_sentence_encoder_dir), output_dir=str(output_dir)
        )
        dataset = [{"anchor": "hello", "positive": "hello", "negative": "world"}]

        with pytest.raises(LoRAApplicationError) as exc_info:
            await ft._train_local(dataset, {"use_lora": True, "epochs": 1})

        assert str(exc_info.value) == (
            f"LoRA could not be applied to {tiny_sentence_encoder_dir} with "
            "target_modules=['q_proj', 'v_proj']; set use_lora=False to "
            "fine-tune the full model"
        )
        assert type(exc_info.value.__cause__) is ValueError
        # PEFT formats the targets as a set, so either order is the same message.
        assert str(exc_info.value.__cause__) in {
            f"Target modules {{{targets}}} not found in the base model. "
            "Please check the target modules and try again."
            for targets in ("'q_proj', 'v_proj'", "'v_proj', 'q_proj'")
        }
        assert not output_dir.exists()
