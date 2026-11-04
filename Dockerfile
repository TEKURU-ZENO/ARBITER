# Multi-stage production Dockerfile for ARBITER Trust Infrastructure

# Stage 1: Builder
FROM python:3.11-slim as builder

WORKDIR /build

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml .
RUN pip install --no-cache-dir --upgrade pip build wheel setuptools

# Copy source and build wheel
COPY . .
RUN pip wheel --no-cache-dir --no-deps --wheel-dir /build/wheels -e .

# Stage 2: Runtime
FROM python:3.11-slim as runner

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Create dedicated non-root user for security
RUN groupadd -g 1000 arbiter && \
    useradd -u 1000 -g arbiter -m -s /bin/bash arbiter

# Copy wheels and source from builder
COPY --from=builder /build/wheels /wheels
RUN pip install --no-cache-dir /wheels/*

COPY --chown=arbiter:arbiter . /app

USER arbiter
ENV PYTHONUNBUFFERED=1 \
    PATH="/home/arbiter/.local/bin:${PATH}" \
    ARBITER_ENV=production

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

CMD ["uvicorn", "arbiter.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
