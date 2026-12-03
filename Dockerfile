FROM pytorch/pytorch:2.2.2-cuda12.1-cudnn8-devel

ENV DEBIAN_FRONTEND=noninteractive \
    CUDA_HOME=/usr/local/cuda \
    PATH=/usr/local/cuda/bin:$PATH \
    LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH \
    TORCH_CUDA_ARCH_LIST="80;86;89;90"

WORKDIR /app

RUN apt-get update -y && apt-get install -y --no-install-recommends \
    build-essential ninja-build wget git dcm2niix libfreetype6 libglu1-mesa-dev \
    libglib2.0-0 libgomp1 libxt-dev xvfb qtbase5-dev jq unzip \
    && rm -rf /var/lib/apt/lists/*

RUN pip install -U pip setuptools wheel packaging ninja

# Force the CUDA-enabled PyTorch 2.2.2 cu121 wheels.
# This preserves the base image version but repairs the env if anything replaced torch.
RUN pip uninstall -y torch torchvision torchaudio || true && \
    pip install --no-cache-dir \
      torch==2.2.2 torchvision==0.17.2 torchaudio==2.2.2 \
      --index-url https://download.pytorch.org/whl/cu121

RUN pip uninstall -y transformers tokenizers huggingface_hub accelerate || true && \
    pip install --no-cache-dir \
      SimpleITK pydicom pandas matplotlib scikit-learn tqdm \
      typing_extensions==4.12.2 \
      "transformers==4.48.3" \
      "accelerate>=0.26.0" \
      "huggingface_hub>=0.26.0" \
      "safetensors"

# Build FlashAttention against the installed Torch 2.2.2 + CUDA 12.1.
# Do NOT use the cu123 prebuilt wheel with this base image.
RUN pip uninstall -y flash-attn flash_attn || true && \
    FLASH_ATTENTION_FORCE_BUILD=1 MAX_JOBS=4 \
    pip install --no-cache-dir "flash-attn==2.6.1" --no-build-isolation

RUN python - <<'PY'
import torch
print("torch:", torch.__version__)
print("torch cuda:", torch.version.cuda)
print("cuda available:", torch.cuda.is_available())
PY

CMD ["/bin/bash"]