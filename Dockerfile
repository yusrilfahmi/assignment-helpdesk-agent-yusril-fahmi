FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# Layer caching: copy & install dependencies lebih dulu
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy source code dan dataset
COPY app/ ./app/
COPY data/ ./data/

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
