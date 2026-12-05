FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app.py .
COPY predict.py .
COPY train.py .
COPY models/ ./models/

EXPOSE 9696

# Change this line — Render needs 0.0.0.0 and reads PORT env variable
CMD ["sh", "-c", "uvicorn app:app --host 0.0.0.0 --port ${PORT:-9696}"]