# Cogniverse clap-embed sidecar. Serves CLAP (laion/clap-htsat-unfused)
# acoustic + text embeddings and voice detection on CPU. The application
# module lives in the CLI modal-inference package; build from the REPO ROOT:
#   docker build -f deploy/clap_embed/Dockerfile -t cogniverse/clap-embed .
FROM python:3.12-slim AS final

# Bound pip network behaviour: the PyTorch/PyPI CDNs stall intermittently and
# pip's defaults (5 retries, 15s socket timeout) abort a multi-GB wheel fetch.
ENV PIP_DEFAULT_TIMEOUT=300 \
    PIP_RETRIES=10

# FireRedVAD's audio event model at a pinned revision.
ARG VOICE_EVENT_MODEL_URL=https://huggingface.co/FireRedTeam/FireRedVAD/resolve/7990aaccc6b7aec1e527743bd30201f2c4a03b8c/AED
ARG VOICE_EVENT_MODEL_SHA256=ad08a4e05b58ca328154e158d24cff57a2fe796ceabb63bb701544c3f7d4f7ad
ARG VOICE_EVENT_CMVN_SHA256=c87f6f13edf0f0ec7535ddfc9cc3387d9268cb234b70182d566c5e2edf3ca473

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        curl \
        ca-certificates \
        # soundfile needs libsndfile; torch/librosa need libgomp.
        libgomp1 \
        libsndfile1 \
    && rm -rf /var/lib/apt/lists/* \
    && update-ca-certificates

WORKDIR /app

COPY deploy/clap_embed/requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

ENV CLAP_EMBED_VOICE_EVENT_MODEL_DIR=/opt/voice-events

# The voice detector's files live in the image: the server runs offline.
RUN mkdir -p "${CLAP_EMBED_VOICE_EVENT_MODEL_DIR}" \
    && curl -fsSL --retry 3 "${VOICE_EVENT_MODEL_URL}/model.pth.tar" \
        -o "${CLAP_EMBED_VOICE_EVENT_MODEL_DIR}/model.pth.tar" \
    && curl -fsSL --retry 3 "${VOICE_EVENT_MODEL_URL}/cmvn.ark" \
        -o "${CLAP_EMBED_VOICE_EVENT_MODEL_DIR}/cmvn.ark" \
    && echo "${VOICE_EVENT_MODEL_SHA256}  ${CLAP_EMBED_VOICE_EVENT_MODEL_DIR}/model.pth.tar" | sha256sum -c - \
    && echo "${VOICE_EVENT_CMVN_SHA256}  ${CLAP_EMBED_VOICE_EVENT_MODEL_DIR}/cmvn.ark" | sha256sum -c -

# The canonical server is import-free of Cogniverse packages, so the image
# carries just this one file plus requirements.txt.
COPY libs/cli/cogniverse_cli/modal_inference/servers/clap.py ./server.py

ENV CLAP_EMBED_MODEL=laion/clap-htsat-unfused \
    CLAP_EMBED_SAMPLE_RATE=48000 \
    HOST=0.0.0.0 \
    PORT=8080 \
    # Cache the downloaded checkpoint at a stable location so a mounted
    # HF cache (hostPath/PVC) keeps it across pod restarts.
    HF_HOME=/root/.cache/huggingface

EXPOSE 8080

# Generous start-period — the first /embed call pulls the ~1.7 GiB
# checkpoint on a cold cache; warm restarts come up in under a minute.
HEALTHCHECK --interval=30s --timeout=5s --start-period=300s --retries=10 \
    CMD curl -fsS http://localhost:8080/health || exit 1

CMD ["python", "server.py"]
