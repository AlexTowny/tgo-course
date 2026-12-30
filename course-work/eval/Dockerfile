FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /eval

COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt

COPY metrics.py run_eval.py export_mlflow.py validate_questions.py questions.jsonl ./

ENTRYPOINT ["python", "run_eval.py"]
