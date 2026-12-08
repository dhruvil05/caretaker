# syntax=docker/dockerfile:1
#
# Caretaker in a container: the MCP server (default) and the dashboard.
#
#   MCP server, what an AI app runs (one short-lived container per app, one shared volume):
#     docker run -i --rm -v caretaker-data:/data ghcr.io/dhruvil05/caretaker
#   Dashboard (published to this computer only):
#     docker run --rm -p 127.0.0.1:8765:8765 -v caretaker-data:/data ghcr.io/dhruvil05/caretaker dashboard
#   Any other command:
#     docker run --rm -v caretaker-data:/data ghcr.io/dhruvil05/caretaker doctor
#
# The search model is downloaded and SHA-256 checked while building, so containers start
# instantly and work offline. Memories live in the volume, never in the image.

ARG PYTHON=python:3.12-slim-bookworm

# ── Build: install the locked runtime dependencies and Caretaker into a venv ────
FROM ${PYTHON} AS build
COPY --from=ghcr.io/astral-sh/uv:0.12.6 /uv /bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
WORKDIR /src

# Dependencies first (exactly the versions in uv.lock, no extras), so code changes reuse this layer.
COPY pyproject.toml uv.lock ./
RUN uv export --frozen --no-dev --no-emit-project -o /tmp/requirements.txt \
 && uv venv /opt/venv \
 && uv pip install --no-config --python /opt/venv/bin/python --require-hashes -r /tmp/requirements.txt

COPY README.md LICENSE ./
COPY src ./src
RUN uv pip install --python /opt/venv/bin/python --no-deps .

# The search-by-meaning model (pinned revision, hash-checked by download_model).
ENV CARETAKER_MODELS_DIR=/opt/caretaker/models CARETAKER_DATA_DIR=/tmp/build-data
RUN /opt/venv/bin/python -c "from caretaker.storage.embedder import download_model; download_model()"

# ── Runtime ──────────────────────────────────────────────────────────────────
FROM ${PYTHON}
ARG VERSION=dev
LABEL org.opencontainers.image.title="Caretaker" \
      org.opencontainers.image.description="Persistent, local-first memory for AI agents over MCP" \
      org.opencontainers.image.source="https://github.com/dhruvil05/caretaker" \
      org.opencontainers.image.licenses="MIT" \
      org.opencontainers.image.version="${VERSION}"

RUN useradd --create-home --uid 1000 caretaker \
 && mkdir /data && chown caretaker:caretaker /data
COPY --from=build /opt/venv /opt/venv
COPY --from=build /opt/caretaker/models /opt/caretaker/models

ENV PATH=/opt/venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    TOKENIZERS_PARALLELISM=false \
    CARETAKER_IN_CONTAINER=1 \
    CARETAKER_DATA_DIR=/data \
    CARETAKER_CONFIG=/data/config.json \
    CARETAKER_MODELS_DIR=/opt/caretaker/models \
    CARETAKER_DASHBOARD_HOST=0.0.0.0

USER caretaker
WORKDIR /data
VOLUME /data
EXPOSE 8765
ENTRYPOINT ["caretaker"]
CMD ["serve"]
