#!/usr/bin/env bash
set -euo pipefail

# Load shared config (version, image name, container name)
source "$(dirname "${BASH_SOURCE[0]}")/config.sh"

# Container name from arg or default
CONTAINER_NAME="${1:-$DEFAULT_CONTAINER_NAME}"

# Check if container exists and is running
if ! docker ps --format '{{.Names}}' | grep -qx "${CONTAINER_NAME}"; then
  echo "❌  Container '${CONTAINER_NAME}' is not running."
  echo ""
  echo "Available running containers:"
  docker ps --format 'table {{.Names}}\t{{.Image}}\t{{.Status}}'
  echo ""
  echo "Start it first with: ./run_docker.sh"
  exit 1
fi

# Attach to the container
echo "🔗  Attaching to '${CONTAINER_NAME}' as user ${USER_NAME}..."
echo ""
docker exec -it "${CONTAINER_NAME}" bash

echo ""
echo "======================================"
echo "Container session ended"
echo "======================================"
echo ""
echo "Container '${CONTAINER_NAME}' is still running."
echo "To re-attach: ./attach.sh"
echo ""
