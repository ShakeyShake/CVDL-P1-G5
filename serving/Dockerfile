# Inference service image. onnxruntime only, no PyTorch, so the image stays small and the
# Cloud Run cold start is fast. The ONNX model set is fetched from Hugging Face at startup
# (CVDL_HF_REPO), not baked into the image, so the same image serves the local or cloud set.
FROM python:3.12-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1

COPY requirements-serve.txt .
RUN pip install --no-cache-dir -r requirements-serve.txt

# Application code and the frozen inference config (weights are downloaded at runtime).
COPY cvdl_infer ./cvdl_infer
COPY app ./app
COPY final_inference.json ./final_inference.json

# Defaults; override at deploy time. CVDL_MODE=cloud loads the six-model ensemble.
ENV CVDL_MODE=cloud \
    CVDL_ONNX_DIR=/app/_weights/onnx \
    CVDL_THREADS=4 \
    CVDL_TARGET=80%

EXPOSE 8080
# Cloud Run provides $PORT; default to 8080 for local docker run.
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8080}"]
