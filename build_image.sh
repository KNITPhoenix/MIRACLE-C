#!/bin/bash
  
set -e
PROJECT_DIR="Write path to your directory"
IMAGE_NAME="Image Name"
CONTAINER_NAME="Container Name"

echo "📦 Step 1: Building container image..."
podman build -t $IMAGE_NAME .

echo "🚀 Step 2: Running container with GPU access..."
podman run -it --rm \
  --name "$CONTAINER_NAME" \
  --shm-size=8g \
  --hooks-dir=/usr/share/containers/oci/hooks.d \
  --device nvidia.com/gpu=all \
  -e HF_HOME=/hf_cache \
  -v "$PROJECT_DIR":"$PROJECT_DIR" \
  -v hf_cache:/hf_cache:Z \
  -w /app \
  "$IMAGE_NAME"