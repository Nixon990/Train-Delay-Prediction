FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 make
WORKDIR /app
COPY . .
RUN pip install --no-cache-dir . && make train
EXPOSE 8000
CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
