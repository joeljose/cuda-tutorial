#!/usr/bin/env bash
set -euo pipefail

# Get current username for user-agnostic image naming
USER_NAME="$(whoami)"

# 1) Image you always run
IMAGE_NAME="${USER_NAME}/cuda_dev:1.0.0"

# 2) Derive a sane default container name from the image
#    e.g. "username/cuda_dev:1.0.0" → "username_cuda_dev"
DEFAULT_CONTAINER_NAME="${IMAGE_NAME%%:*}"
DEFAULT_CONTAINER_NAME="${DEFAULT_CONTAINER_NAME//\//_}"

# 3) Argument parsing: 0 or 1 args allowed
if [ $# -gt 1 ]; then
  echo "❌  ERROR: Too many arguments."
  echo "    Usage: $0 [container_name]"
  exit 1
fi

# 4) Set container name to either the passed arg or our default
CONTAINER_NAME="${1:-$DEFAULT_CONTAINER_NAME}"

USER_ID="$(id -u)"
GROUP_ID="$(id -g)"

# Get the absolute path to the repository root (parent of docker-dev)
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

echo "======================================"
echo "🚀 CUDA Development Environment Runner"
echo "======================================"
echo ""
echo "Configuration:"
echo "  User:       ${USER_NAME} (${USER_ID}:${GROUP_ID})"
echo "  Image:      ${IMAGE_NAME}"
echo "  Container:  ${CONTAINER_NAME}"
echo "  Mount:      ${REPO_ROOT} -> /home/${USER_NAME}/cuda"
echo ""

# 5) If a container by this name exists, stop & remove it
if docker ps -a --format '{{.Names}}' | grep -qx "${CONTAINER_NAME}"; then
  echo "⚙️  Found existing container '${CONTAINER_NAME}'. Stopping & removing…"
  docker stop "${CONTAINER_NAME}" || true
  docker rm   "${CONTAINER_NAME}" || true
fi

# 6) Run fresh container in detached mode
echo "🔨 Creating and starting new container..."
docker run -d \
  --restart unless-stopped \
  --gpus all \
  -e CONTAINER_NAME="${CONTAINER_NAME}" \
  -e TERM=xterm-256color \
  -v "${REPO_ROOT}":/home/"${USER_NAME}"/cuda \
  -w /home/"${USER_NAME}"/cuda \
  --name "${CONTAINER_NAME}" \
  "${IMAGE_NAME}" \
  bash -c "while true; do sleep 3600; done"

echo ""
echo "======================================"
echo "✅ Container started successfully!"
echo "======================================"
echo ""
echo "Attaching to container..."
echo ""

# Attach immediately
docker exec -it "${CONTAINER_NAME}" bash

echo ""
echo "======================================"
echo "Container session ended"
echo "======================================"
echo ""
echo "Container '${CONTAINER_NAME}' is still running in the background."
echo ""
echo "To re-attach:     ./attach.sh"
echo "To stop:          docker stop ${CONTAINER_NAME}"
echo "To remove:        docker rm ${CONTAINER_NAME}"
echo ""
