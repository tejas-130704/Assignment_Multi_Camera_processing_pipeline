# ─────────────────────────────────────────────────────────────
# Multi-Camera Tracking Pipeline — Docker Image
# Base: CUDA 11.8 + cuDNN 8 + Ubuntu 22.04 + Python 3.12
# ─────────────────────────────────────────────────────────────

FROM nvidia/cuda:11.8.0-cudnn8-runtime-ubuntu22.04

# ── System packages ───────────────────────────────────────────
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        software-properties-common \
    && add-apt-repository ppa:deadsnakes/ppa \
    && apt-get update && apt-get install -y --no-install-recommends \
        python3.12 \
        python3.12-dev \
        python3.12-distutils \
        python3-pip \
        # OpenCV headless runtime deps
        libgl1 \
        libglib2.0-0 \
        libsm6 \
        libxext6 \
        libxrender-dev \
        # General utils
        curl \
        git \
    && rm -rf /var/lib/apt/lists/*

# ── Make python3.12 the default ───────────────────────────────
RUN update-alternatives --install /usr/bin/python python /usr/bin/python3.12 1 \
 && update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.12 1 \
 && curl -sS https://bootstrap.pypa.io/get-pip.py | python3.12

# ── Upgrade pip ───────────────────────────────────────────────
RUN pip install --upgrade pip

# ── PyTorch (CUDA 11.8 wheel) — installed first to avoid
#    pip solver conflicts with the rest of requirements.txt ────
RUN pip install --no-cache-dir \
        torch==2.1.0+cu118 \
        torchvision==0.16.0+cu118 \
        --extra-index-url https://download.pytorch.org/whl/cu118

# ── Python dependencies from requirements.txt ────────────────
WORKDIR /app
COPY requirements.txt .

# Install all deps except torch/torchvision (already installed above)
RUN grep -v -E "^torch(vision)?==" requirements.txt > requirements_no_torch.txt \
 && pip install --no-cache-dir -r requirements_no_torch.txt \
 && rm requirements_no_torch.txt

# ── Copy source code (models/videos are bind-mounted) ─────────
COPY baseline/  ./baseline/
COPY optimized/ ./optimized/

# ── Environment ───────────────────────────────────────────────
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    # torchreid pretrained weights cache directory
    TORCH_HOME=/tmp/torch

# ── Entrypoint: export ONNX then run pipeline ─────────────────
# 1. export_onnx.py  — converts yolov8n.pt → yolov8n.onnx
#                      (skips automatically if already dynamic)
# 2. main_optimized.py — full multi-camera tracking pipeline
WORKDIR /app/optimized
CMD ["sh", "-c", "python export_onnx.py && python main_optimized.py"]
