# =============================================================================
# Stage 1: Builder (install exact production dependencies with uv)
# =============================================================================
FROM python:3.12-slim AS builder

# Copy the official uv binary directly from Astral's distroless image
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

WORKDIR /app

# Enable bytecode compilation and copy mode for cleaner container layers
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy

# Install dependencies first (cached Docker layer unless pyproject.toml / uv.lock change)
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

# Copy application code and versioned prompts
COPY app ./app
COPY prompts ./prompts


# =============================================================================
# Stage 2: Minimal Runtime (non-root user, no build tools, Cloud Run ready)
# =============================================================================
FROM python:3.12-slim AS runtime

WORKDIR /app

# Create a non-root user for container security best practices
RUN groupadd --system appgroup && useradd --system --gid appgroup appuser

# Copy only the built virtualenv and runtime assets from the builder stage
COPY --from=builder --chown=appuser:appgroup /app/.venv /app/.venv
COPY --from=builder --chown=appuser:appgroup /app/app /app/app
COPY --from=builder --chown=appuser:appgroup /app/prompts /app/prompts

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PORT=8080

USER appuser

EXPOSE 8080

# Cloud Run injects $PORT (defaults to 8080); shell form expands ${PORT}
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8080}"]
