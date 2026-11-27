# syntax=docker/dockerfile:1

# QVision AI: CPU-only Streamlit app.
#   docker build -t qvision-ai .
#   docker run --rm -p 127.0.0.1:8501:8501 -v qvision-cache:/home/app/.cache qvision-ai
# Then open http://localhost:8501. Model weights download on first use into the volume.
#
# "Upload" and "Camera photo" work in the container. "Live camera" reads a webcam attached to
# the machine running the app, which Docker Desktop on Windows and macOS does not pass through.

ARG PYTHON_VERSION=3.12

# ---------------------------------------------------------------- dependencies
FROM python:${PYTHON_VERSION}-slim-bookworm AS build

RUN python -m venv /opt/venv

# requirements.txt points at the official CPU PyTorch index, so no CUDA packages are pulled.
RUN --mount=type=bind,source=requirements.txt,target=/tmp/requirements.txt \
    --mount=type=cache,target=/root/.cache/pip \
    /opt/venv/bin/pip install --disable-pip-version-check -r /tmp/requirements.txt

# ---------------------------------------------------------------- runtime
FROM python:${PYTHON_VERSION}-slim-bookworm AS runtime

# libglib2.0-0 is needed by OpenCV (headless), libgomp1 by PyTorch and scikit-learn.
RUN --mount=type=cache,target=/var/cache/apt,sharing=locked \
    --mount=type=cache,target=/var/lib/apt,sharing=locked \
    apt-get update && apt-get install -y --no-install-recommends libglib2.0-0 libgomp1

RUN groupadd --system --gid 1001 app && \
    useradd --system --uid 1001 --gid app --create-home --home-dir /home/app app

ENV PATH=/opt/venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HF_HOME=/home/app/.cache/huggingface \
    TORCH_HOME=/home/app/.cache/torch \
    EASYOCR_MODULE_PATH=/home/app/.cache/easyocr \
    MPLCONFIGDIR=/home/app/.cache/matplotlib

WORKDIR /app

COPY --from=build /opt/venv /opt/venv
COPY . .

# Only the two caches need to be writable; the code stays owned by root.
RUN mkdir -p /app/cache /home/app/.cache && \
    chown -R app:app /app/cache /home/app/.cache

USER app

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health', timeout=4)"]

ENTRYPOINT ["streamlit", "run", "app.py", \
    "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]
