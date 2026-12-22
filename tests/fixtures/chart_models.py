"""The text models the chart defines but ships switched off."""

OPT_IN_TEXT_MODELS = ("denseon", "colbert_pylate", "code_colbert_pylate")

TEXT_MODELS_ON = tuple(f"inference.{name}.enabled=true" for name in OPT_IN_TEXT_MODELS)
"""The value assignments that switch all three on."""

SET_TEXT_MODELS_ON = tuple(
    argument for value in TEXT_MODELS_ON for argument in ("--set", value)
)
"""The same as helm arguments."""
