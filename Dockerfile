# syntax=docker/dockerfile:1
# RAG-KT runtime image: pinned Python 3.12, dependencies installed via uv.
FROM python:3.12-slim

# Pin uv from its official image (tag `latest` is resolved at build time).
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

ENV PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy

WORKDIR /app

COPY pyproject.toml uv.lock README.md LICENSE ./
COPY src ./src
COPY app ./app

RUN uv sync --frozen --no-dev

ENV PATH="/app/.venv/bin:$PATH"

ENTRYPOINT ["rag-kt"]
CMD ["--help"]
