# syntax=docker/dockerfile:1
# La misma imagen sirve a los tres procesos; cada servicio define su comando.
FROM ghcr.io/astral-sh/uv:0.14.0 AS uv

FROM python:3.13-slim AS build
COPY --from=uv /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-default-groups

FROM python:3.13-slim
ENV PYTHONUNBUFFERED=1 PATH=/app/.venv/bin:$PATH
WORKDIR /app
RUN useradd --system --uid 10001 app
COPY --from=build /app/.venv .venv
COPY src src
COPY main/main.py main/main.py
COPY migrations migrations
COPY alembic.ini ./
USER app
EXPOSE 8080
CMD ["sh", "-c", "exec uvicorn main.main:app --host 0.0.0.0 --port ${PORT:-8080} --no-access-log"]
