#!/usr/bin/env bash
# Shared configuration for Docker scripts
# Update version here — all scripts source this file.

IMAGE_VERSION="1.0.0"
USER_NAME="$(whoami)"
IMAGE_NAME="${USER_NAME}/cuda_dev:${IMAGE_VERSION}"

DEFAULT_CONTAINER_NAME="${IMAGE_NAME%%:*}"
DEFAULT_CONTAINER_NAME="${DEFAULT_CONTAINER_NAME//\//_}"
