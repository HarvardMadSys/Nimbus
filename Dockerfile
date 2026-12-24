# syntax=docker/dockerfile:1
FROM python:3.12.16-slim AS build
COPY --from=ghcr.io/astral-sh/uv:0.11.3@sha256:90bbb3c16635e9627f49eec6539f956d70746c409209041800a0280b93152823 /uv /usr/local/bin/uv
WORKDIR /app
COPY pyproject.toml uv.lock README.md LICENSE ./
RUN uv sync --locked --no-dev --extra manager --no-install-project
COPY llm_nimbus/ llm_nimbus/
RUN uv sync --locked --no-dev --extra manager --no-editable

FROM python:3.12.16-slim
WORKDIR /app
COPY --from=build /app/.venv .venv
COPY --chmod=755 docker/entrypoint.sh /usr/local/bin/nimbus
ENV PATH="/app/.venv/bin:$PATH" HF_HOME=/app/var/data/huggingface
ENTRYPOINT ["/usr/local/bin/nimbus"]
CMD ["server", "--help"]
