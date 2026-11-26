# Agent End-to-End Settings

`test_config.py` holds env-driven settings for agent end-to-end runs:
`E2E_CONFIG`, `MODEL_CONFIGS`, `get_model_config`, `is_service_available` and
`get_available_models`. This directory has no test module.

Agent tests that call a real LM live in `tests/agents/integration/` and carry
the `requires_lm` marker. Every LM a test uses is served by the
`cogniverse-e2e` cluster (the chat model is `google/gemma-4-e4b-it` on the
`vllm_llm_student` service); nothing runs a model on the developer host. See
"Model endpoints" in `docs/testing/TESTING_GUIDE.md`. Full-stack end-to-end
tests live in `tests/e2e/`.
