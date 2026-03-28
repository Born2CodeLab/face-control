ARG PYTHON_VERSION=3.13

FROM python:${PYTHON_VERSION} AS builder

ARG EXTRA="--extra ml_safe_detector --extra cpu"

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

WORKDIR /app

COPY "pyproject.toml" "uv.lock" ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --link-mode=copy --locked --no-group dev ${EXTRA}

FROM python:${PYTHON_VERSION}-slim

ARG _USER=appuser
ARG _GROUP=appgroup

WORKDIR /app

ENV DEBIAN_FRONTEND=noninteractive
RUN groupadd ${_GROUP} && useradd --no-log-init -r --no-create-home -G ${_GROUP} ${_USER} && \
    apt-get update && apt-get install -y libmagic1 procps \
    wget \
    curl \
    ca-certificates \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgomp1 \
    libffi-dev \
    libssl-dev \
    libgl1 libglvnd0 libegl1 \
    build-essential ninja-build \
    && rm -rf /var/lib/apt/lists/* \
    && mkdir -p /app/models && chown -R ${_USER}:${_GROUP} /app/models

COPY --from=builder /app/.venv /app/.venv
COPY --from=builder /app/pyproject.toml ./
COPY --chown=${_USER}:${_GROUP} ./ ./
COPY --chmod=+x  *.sh ./


ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH=/app/.venv/bin/:$PATH \
    VIRTUAL_ENV=/app/.venv \
    PYTHONPATH="/app"

#USER ${_USER}

ENTRYPOINT ["/app/entrypoint.sh"]
