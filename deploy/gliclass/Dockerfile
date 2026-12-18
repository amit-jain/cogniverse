# GLiClass sidecar — the gateway's index router with per-tenant LoRA adapters.
#
# The base is selected per torch backend: ``--build-arg
# TORCH_BACKEND=cpu|cuda|rocm`` follows the service's device. rocm runs on the
# official rocm/pytorch image, whose ROCm userspace the GPU needs and whose
# runtime leaves no thread polling an idle GPU; cpu and cuda install the
# workspace-pinned torch wheel. The pinned checkpoint is not baked in: the
# chart's model-warm step puts it in the model cache and the server loads it
# from there with the Hub offline.
ARG TORCH_BACKEND=cpu
ARG ROCM_BASE=rocm/pytorch:rocm7.2.2_ubuntu24.04_py3.12_pytorch_release_2.9.1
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

# rocm/pytorch ships its own torch+rocm build.
ARG TORCH_BACKEND
RUN case "$TORCH_BACKEND" in \
        rocm) echo "rocm/pytorch base ships torch+rocm; skipping install" ;; \
        cuda) pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cu128 \
              --extra-index-url https://pypi.org/simple "torch==2.8.0" ;; \
        cpu) pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu \
              --extra-index-url https://pypi.org/simple "torch==2.8.0" ;; \
        *) echo "unknown TORCH_BACKEND '$TORCH_BACKEND'" >&2; exit 1 ;; \
    esac

COPY deploy/gliclass/requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt \
    && python -c "import torch, gliclass, peft"

# The canonical server lives in the CLI modal-inference package. Build from
# the repository root so this source path is available to Docker.
COPY libs/cli/cogniverse_cli/modal_inference/servers/gliclass.py ./server.py

ENV MODEL_NAME=knowledgator/gliclass-v4-edge \
    MODEL_REVISION=885af1af8a07edf4ed34df83ca0d995ed8201283 \
    HOST=0.0.0.0 \
    PORT=8080 \
    HF_HOME=/root/.cache/huggingface

EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=5s --start-period=180s --retries=10 \
    CMD curl -fsS http://localhost:8080/health || exit 1

CMD ["python", "server.py"]
