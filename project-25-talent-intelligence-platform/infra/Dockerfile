FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir openai fastapi uvicorn pydantic langsmith boto3 sagemaker python-dotenv
COPY app/ ./app/
COPY langsmith_config.py .
EXPOSE 8000
CMD ["uvicorn", "app.api:app", "--host", "0.0.0.0", "--port", "8000"]
