FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir langgraph langchain langchain-openai langchain-pinecone pinecone-client openai fastapi uvicorn pydantic sqlalchemy psycopg2-binary langsmith python-dotenv tiktoken
COPY backend/ ./backend/
COPY langsmith_config.py .
EXPOSE 8080
CMD ["uvicorn", "backend.app.api:app", "--host", "0.0.0.0", "--port", "8080"]
