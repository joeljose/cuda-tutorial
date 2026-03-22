#!/usr/bin/env bash
set -euo pipefail

# Get current username for user-agnostic image naming
USER_NAME="$(whoami)"

# 1) The image you always build
IMAGE_NAME="${USER_NAME}/cuda_dev:1.0.0"

echo "======================================"
echo "🔧 CUDA Development Environment Builder"
echo "======================================"
echo ""
echo "Building Docker image:"
echo "  Username: ${USER_NAME}"
echo "  UID:      $(id -u)"
echo "  GID:      $(id -g)"
echo "  Image:    ${IMAGE_NAME}"
echo ""

# 2) Stop & remove any containers based on this image
containers=$(docker ps -a -q --filter ancestor="${IMAGE_NAME}" 2>/dev/null || true)
if [ -n "$containers" ]; then
  echo "⚙️  Found containers from image '${IMAGE_NAME}'. Stopping & removing…"
  docker stop $containers
  docker rm   $containers
fi

# 3) If the image already exists, remove it
if docker images --format '{{.Repository}}:{{.Tag}}' | grep -qx "${IMAGE_NAME}"; then
  echo "⚙️  Found existing image '${IMAGE_NAME}'. Removing…"
  docker rmi "${IMAGE_NAME}"
fi

# 4) Build the Docker image with UID/GID/USERNAME args
echo ""
echo "🔨 Building Docker image..."
docker build \
  --build-arg USER_ID="$(id -u)" \
  --build-arg GROUP_ID="$(id -g)" \
  --build-arg USER_NAME="${USER_NAME}" \
  -t "${IMAGE_NAME}" \
  .

echo ""
echo "======================================"
echo "✅ Docker image built successfully!"
echo "======================================"
echo ""
echo "To run the container, use:"
echo "  ./run_docker.sh"
echo ""
echo "Or with a custom container name:"
echo "  ./run_docker.sh my-cuda-session"
echo ""
