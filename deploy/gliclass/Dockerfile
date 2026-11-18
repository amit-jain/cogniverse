# GLiClass sidecar — the gateway's index router with per-tenant LoRA adapters.
#
# CPU PyTorch at the versions the adapters are trained with. The pinned
# checkpoint is not baked in: the chart's model-warm step puts it in the model
# cache and the server loads it from there with the Hub offline.
FROM python:3.12-slim

ENV PIP_DEFAULT_TIMEOUT=300 \
    PIP_RETRIES=10

RUN apt-get update && apt-get install -y --no-install-recommends \
        curl \
        ca-certificates \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && update-ca-certificates

WORKDIR /app

COPY deploy/gliclass/requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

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
