FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8000

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements-deploy.txt ./
RUN pip install --no-cache-dir -r requirements-deploy.txt

COPY backend ./backend
COPY skin_classifier ./skin_classifier
COPY brain_of_the_doctor.py voice_of_the_patient.py voice_of_the_doctor.py ./
COPY models/skin_v1/labels.json models/skin_v1/model_config.json models/skin_v1/phase3_evaluation_report.json ./models/skin_v1/

EXPOSE 8000

CMD ["sh", "-c", "python backend/download_models.py || true; exec uvicorn backend.main:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1"]
