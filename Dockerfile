# RAG-KT runtime image: pinned Python 3.12, dependencies installed via uv.
#
# All network-touching inputs are parameterized so the image can be built
# behind restricted networks (e.g. mainland China) without editing this file:
#   docker compose build \
#     --build-arg BASE_IMAGE=docker.m.daocloud.io/library/python:3.12-slim \
#     --build-arg PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple
ARG BASE_IMAGE=python:3.12-slim
ARG PIP_INDEX_URL=https://pypi.org/simple
FROM ${BASE_IMAGE}

# Pin uv from its official image (tag `latest` is resolved at build time).
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

ARG PIP_INDEX_URL
ENV PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PIP_INDEX_URL=${PIP_INDEX_URL} \
    UV_DEFAULT_INDEX=${PIP_INDEX_URL}

WORKDIR /app

COPY pyproject.toml uv.lock README.md LICENSE ./
COPY src ./src
COPY app ./app

RUN uv sync --frozen --no-dev

ENV PATH="/app/.venv/bin:$PATH"

ENTRYPOINT ["rag-kt"]
CMD ["--help"]
