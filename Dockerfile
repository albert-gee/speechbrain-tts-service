# Stage 1: Builder
FROM python:3.11-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt /app/requirements.txt

RUN python -m pip install --upgrade pip setuptools wheel && \
    python -m pip wheel --wheel-dir /wheels -r /app/requirements.txt && \
    python -m pip install --no-index --find-links=/wheels -r /app/requirements.txt

COPY src/download_model.py /app/download_model.py

ARG TTS_FRONTEND=fastspeech2
ARG TTS_VOCODER=hifigan-ljspeech
ENV TTS_FRONTEND=${TTS_FRONTEND} \
    TTS_VOCODER=${TTS_VOCODER}

RUN python /app/download_model.py

# Stage 2: Runtime
FROM python:3.11-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
    libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

RUN groupadd -r app && useradd -r -g app -m -d /home/app -s /sbin/nologin app

WORKDIR /home/app

COPY --from=builder /wheels /wheels
COPY --from=builder /app/requirements.txt /tmp/requirements.txt

RUN python -m pip install --no-index --find-links=/wheels --no-cache-dir -r /tmp/requirements.txt && \
    rm -rf /wheels /tmp/requirements.txt

COPY --chown=app:app . /home/app/
RUN rm -f /home/app/src/download_model.py

COPY --from=builder --chown=app:app /app/pretrained_models /home/app/src/pretrained_models

USER app
WORKDIR /home/app/src

EXPOSE 8000

CMD ["gunicorn", "app:app", "--workers", "1", "--worker-class", "uvicorn.workers.UvicornWorker", "--bind", "0.0.0.0:8000", "--timeout", "120", "--access-logfile", "-"]
