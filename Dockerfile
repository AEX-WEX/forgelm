# ForgeLM CPU image: training CLI, generation CLI, FastAPI server and the test suite.
#
#   docker build -t forgelm .
#   docker run --rm forgelm pytest -q
#   docker run --rm -v "$PWD/runs/tiny_gpu/model:/models/forgelm:ro" -p 8000:8000 forgelm
#
# NOTE: this file has not been built by the author (the development laptop has no
# running Docker daemon / WSL distro). Treat it as a reviewed starting point.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HUB_DISABLE_TELEMETRY=1 \
    USE_HUB_KERNELS=NO

WORKDIR /app

# CPU-only PyTorch keeps the image small; swap the index URL for a CUDA build if needed.
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch

COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install --no-cache-dir -e ".[serve,dev]"

COPY configs ./configs
COPY benchmarks ./benchmarks
COPY tests ./tests

EXPOSE 8000
CMD ["forgelm-serve", "--model", "/models/forgelm", "--host", "0.0.0.0", "--port", "8000", "--device", "cpu"]
