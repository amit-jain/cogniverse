# pplx-page-embed sidecar: pplx-embed-v2-context page-band and query vectors.
#
# The base is selected per torch backend: ``--build-arg
# TORCH_BACKEND=cpu|cuda|rocm`` follows the service's device. rocm derives
# from the vLLM ROCm image, whose torch, torchvision and transformers builds
# run this model's image code on the GPU; cpu and cuda install the
# workspace-pinned torch wheels and the pinned requirements. The pinned
# checkpoint is not baked in: the chart's model-warm step puts it in the model
# cache and the server loads it from there with the Hub offline.
ARG TORCH_BACKEND=cpu
ARG ROCM_BASE=vllm/vllm-openai-rocm:v0.35.0
ARG CUDA_BASE=nvidia/cuda:12.8.0-runtime-ubuntu24.04
ARG CPU_BASE=python:3.12-slim

# Each variant names the device its torch build serves by default.
FROM ${ROCM_BASE} AS rocm-base
ENV DEVICE=cuda
FROM ${CUDA_BASE} AS cuda-base
ENV DEVICE=cuda
FROM ${CPU_BASE} AS cpu-base
ENV DEVICE=cpu
FROM ${TORCH_BACKEND}-base AS final

ENV PIP_DEFAULT_TIMEOUT=300 \
    PIP_RETRIES=10

RUN apt-get update && apt-get install -y --no-install-recommends \
        curl \
        ca-certificates \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && update-ca-certificates

WORKDIR /app

COPY deploy/pplx_page_embed/requirements.txt ./
# The vLLM ROCm image ships every package the server imports.
ARG TORCH_BACKEND
RUN case "$TORCH_BACKEND" in \
        rocm) echo "vLLM ROCm base ships the server's packages; skipping install" ;; \
        cuda) pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cu128 \
              --extra-index-url https://pypi.org/simple "torch==2.8.0" "torchvision==0.23.0" \
              && pip install --no-cache-dir -r requirements.txt ;; \
        cpu) pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu \
              --extra-index-url https://pypi.org/simple "torch==2.8.0" "torchvision==0.23.0" \
              && pip install --no-cache-dir -r requirements.txt ;; \
        *) echo "unknown TORCH_BACKEND '$TORCH_BACKEND'" >&2; exit 1 ;; \
    esac \
    && python3 -c "import torch, torchvision, transformers, PIL, fastapi, uvicorn"

# The canonical server lives in the CLI modal-inference package. Build from
# the repository root so this source path is available to Docker.
COPY libs/cli/cogniverse_cli/modal_inference/servers/pplx_page.py ./server.py

ENV MODEL_NAME=perplexity-ai/pplx-embed-v2-context-0.6b \
    MODEL_REVISION=91073e9a1fa6f797033647ee7acc6ff27aad77fb \
    HOST=0.0.0.0 \
    PORT=8080 \
    HF_HOME=/root/.cache/huggingface

EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=5s --start-period=180s --retries=10 \
    CMD curl -fsS http://localhost:8080/health || exit 1

# The vLLM base starts its own server; this image starts the page embedder.
ENTRYPOINT []
CMD ["python3", "server.py"]
