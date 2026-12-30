FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt

COPY load.py .

# The one-shot loader runs as root so it can write a downloaded events.csv into
# the bind-mounted ./data/raw directory even when the host directory is owned
# by a different UID.
CMD ["python", "load.py"]
