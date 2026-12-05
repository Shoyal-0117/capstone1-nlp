# Dockerfile
FROM python:3.11-slim

# Set working directory
WORKDIR /app

# Install dependencies first (layer caching)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy source code
COPY app.py .
COPY predict.py .
COPY train.py .

# Copy saved artifacts
COPY models/ ./models/

# Expose port
EXPOSE 9696

# Run FastAPI app
CMD ["python", "app.py"]