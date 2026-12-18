# The optimization CLI's GPU training modes (router adapter training): the
# runtime and finetuning packages at their locked versions on the ROCm torch
# the base image ships for the GPU. Torch and the CUDA wheels only torch pulls
# in are pruned from the locked set, so the base's torch is the one imported.
ARG ROCM_BASE=rocm/pytorch:rocm7.2.2_ubuntu24.04_py3.12_pytorch_release_2.9.1

FROM python:3.12-slim AS requirements
COPY --from=ghcr.io/astral-sh/uv:0.12.19 /uv /usr/local/bin/uv
WORKDIR /src
COPY pyproject.toml uv.lock ./
COPY libs/sdk ./libs/sdk
COPY libs/foundation ./libs/foundation
COPY libs/evaluation ./libs/evaluation
COPY libs/core ./libs/core
COPY libs/synthetic ./libs/synthetic
COPY libs/vespa ./libs/vespa
COPY libs/agents ./libs/agents
COPY libs/telemetry-phoenix ./libs/telemetry-phoenix
COPY libs/runtime ./libs/runtime
COPY libs/finetuning ./libs/finetuning
RUN uv export --frozen --no-hashes --no-dev --no-default-groups \
        --no-emit-workspace \
        --package cogniverse-runtime --package cogniverse-finetuning \
        --prune torch \
        -o /requirements.txt

FROM ${ROCM_BASE}
COPY --from=ghcr.io/astral-sh/uv:0.12.19 /uv /usr/local/bin/uv
ENV UV_CONCURRENT_DOWNLOADS=4 \
    UV_HTTP_TIMEOUT=300
# The Ubuntu 24.04 base owns uid 1000 as `ubuntu`.
RUN userdel -r ubuntu \
    && useradd -m -u 1000 cogniverse \
    && mkdir -p /app /data /logs \
    && chown -R cogniverse:cogniverse /app /data /logs
WORKDIR /app
COPY --from=requirements /requirements.txt /tmp/requirements.txt
RUN --mount=type=cache,target=/root/.cache/uv,sharing=locked \
    uv pip install --python /opt/venv/bin/python --no-deps -r /tmp/requirements.txt
COPY --chown=cogniverse:cogniverse pyproject.toml uv.lock ./
COPY --chown=cogniverse:cogniverse libs/sdk ./libs/sdk
COPY --chown=cogniverse:cogniverse libs/foundation ./libs/foundation
COPY --chown=cogniverse:cogniverse libs/evaluation ./libs/evaluation
COPY --chown=cogniverse:cogniverse libs/core ./libs/core
COPY --chown=cogniverse:cogniverse libs/synthetic ./libs/synthetic
COPY --chown=cogniverse:cogniverse libs/vespa ./libs/vespa
COPY --chown=cogniverse:cogniverse libs/agents ./libs/agents
COPY --chown=cogniverse:cogniverse libs/telemetry-phoenix ./libs/telemetry-phoenix
COPY --chown=cogniverse:cogniverse libs/runtime ./libs/runtime
COPY --chown=cogniverse:cogniverse libs/finetuning ./libs/finetuning
ARG SETUPTOOLS_SCM_PRETEND_VERSION
ENV SETUPTOOLS_SCM_PRETEND_VERSION=${SETUPTOOLS_SCM_PRETEND_VERSION}
RUN --mount=type=cache,target=/root/.cache/uv,sharing=locked \
    uv pip install --python /opt/venv/bin/python --no-deps \
        -e ./libs/sdk -e ./libs/foundation -e ./libs/evaluation -e ./libs/core \
        -e ./libs/synthetic -e ./libs/vespa -e ./libs/agents \
        -e ./libs/telemetry-phoenix -e ./libs/runtime -e ./libs/finetuning \
    && /opt/venv/bin/python -c "import torch, gliclass, peft, cogniverse_finetuning, cogniverse_runtime.optimization_cli"
COPY --chown=cogniverse:cogniverse configs/schemas ./configs/schemas
COPY --chown=cogniverse:cogniverse configs/config.json ./configs/config.json
USER cogniverse
ENV PYTHONUNBUFFERED=1 \
    LITELLM_LOCAL_MODEL_COST_MAP=True \
    MALLOC_ARENA_MAX=2 \
    PATH="/opt/venv/bin:$PATH"
CMD ["python", "-m", "cogniverse_runtime.optimization_cli", "--help"]
