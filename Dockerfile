# Engine-focused image: build C kernels, test, optional throughput benchmark.
FROM python:3.12-slim-bookworm

RUN apt-get update \
    && apt-get install -y --no-install-recommends g++ \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml setup.py requirements.txt README.md ./
COPY engine ./engine
COPY workbench ./workbench
COPY tests ./tests
COPY benchmarks ./benchmarks
COPY scripts ./scripts

RUN pip install --no-cache-dir -e ".[dev]" \
    && python scripts/build_native.py

CMD ["pytest", "-q"]
