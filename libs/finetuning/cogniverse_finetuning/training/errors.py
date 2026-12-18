"""Errors raised by the local trainers."""


class LoRAApplicationError(RuntimeError):
    """PEFT could not attach LoRA adapters to the base model.

    Raised only when ``use_lora`` is true; full fine-tuning requires an
    explicit ``use_lora=False``.
    """

    def __init__(self, base_model: str, target_modules: list[str]):
        super().__init__(
            f"LoRA could not be applied to {base_model} with "
            f"target_modules={list(target_modules)}; set use_lora=False to "
            "fine-tune the full model"
        )
        self.base_model = base_model
        self.target_modules = list(target_modules)
