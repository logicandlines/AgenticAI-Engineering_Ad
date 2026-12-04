FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir langgraph langchain langchain-openai openai fastapi uvicorn pydantic requests langsmith python-dotenv tiktoken
COPY app/ ./app/
COPY utils/ ./utils/
COPY langsmith_config.py .
EXPOSE 8080
CMD ["uvicorn", "app.api:app", "--host", "0.0.0.0", "--port", "8080"]
