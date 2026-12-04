FROM public.ecr.aws/lambda/python:3.11
COPY requirements.txt .
RUN pip install torch --extra-index-url https://download.pytorch.org/whl/cpu
RUN pip install numpy pandas scikit-learn boto3 python-dotenv
COPY app/ ./app/
COPY model_weights/ ./model_weights/
ENV MODEL_PATH=/var/task/model_weights/fraud_detector.pt
CMD ["app.kinesis_handler.handler"]
