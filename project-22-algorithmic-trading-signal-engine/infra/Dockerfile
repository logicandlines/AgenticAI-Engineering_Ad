FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir openai fastapi uvicorn pydantic python-dotenv langsmith
COPY app/ ./app/
COPY langsmith_config.py .
EXPOSE 8080
CMD ["uvicorn", "app.api:app", "--host", "0.0.0.0", "--port", "8080"]
