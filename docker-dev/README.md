# CUDA Development Docker Environment

This directory contains Docker configuration for a minimal CUDA development environment with GPU support.

## Features

- **CUDA 12.2.0** with development tools
- **Ubuntu 22.04** base
- **Minimal installation**: build-essential, cmake, vim, git only
- User-specific UID/GID mapping (no permission issues)
- GPU passthrough support via `--gpus all`
- Persistent container (data saved between sessions)

## Prerequisites

- Docker installed
- NVIDIA Docker runtime (nvidia-docker2)
- NVIDIA GPU with compatible drivers

### Installing NVIDIA Docker Support

```bash
# Ubuntu/Debian
distribution=$(. /etc/os-release;echo $ID$VERSION_ID)
curl -s -L https://nvidia.github.io/nvidia-docker/gpgkey | sudo apt-key add -
curl -s -L https://nvidia.github.io/nvidia-docker/$distribution/nvidia-docker.list | \
    sudo tee /etc/apt/sources.list.d/nvidia-docker.list

sudo apt-get update
sudo apt-get install -y nvidia-docker2
sudo systemctl restart docker
```

## Usage

### 1. Build the Docker Image

The build script automatically captures your username, UID, and GID:

```bash
cd docker-dev
./build_docker.sh
```

This creates an image named `<username>/cuda-dev-tutorial:1.0.0` with a user matching your system user.

### 2. Run the Container

```bash
./run_docker.sh
```

Or with a custom container name:

```bash
./run_docker.sh my-cuda-session
```

This will:
- Remove any existing container with the same name
- Create a fresh container running in detached mode
- Mount the tutorial repository to `/home/<your-username>/cuda`
- Enable GPU access via `--gpus all`
- Attach you to an interactive bash session
- Container persists after you exit

### 3. Inside the Container

Your tutorial directory is mounted at `/home/<your-username>/cuda`:

```bash
# Navigate to an exercise
cd exercise-01-vector-add

# Build and run
./build.sh
./run.sh
```

You'll see a colorful prompt showing:
- Username and hostname in green
- Container name with Docker icon in cyan
- Current time in yellow
- Working directory in blue

### 4. Exit and Re-enter

- **Exit**: Type `exit` or press `Ctrl+D` (container keeps running)
- **Re-enter**: Run `./attach.sh` to reconnect to the running container

```bash
./attach.sh
```

Or attach to a specific container:

```bash
./attach.sh my-cuda-session
```

## Container Management

### Check if Container is Running

```bash
docker ps
```

### Stop the Container

```bash
docker stop <username>_cuda-dev-tutorial
```

### Remove the Container

```bash
docker rm <username>_cuda-dev-tutorial
```

### Remove the Image

```bash
docker rmi <username>/cuda-dev-tutorial:1.0.0
```

### Complete Rebuild

The build script automatically handles cleanup:

```bash
./build_docker.sh  # Stops/removes old containers and images
```

## Verify GPU Access

Inside the container:

```bash
nvidia-smi
nvcc --version
```

## Troubleshooting

### "docker: Error response from daemon: could not select device driver"

Install NVIDIA Docker runtime (see Prerequisites above).

### Permission Denied

The build script should handle this automatically by matching UIDs/GIDs. If issues persist:

1. Rebuild the image: `./build_docker.sh`
2. Remove and recreate container: The run script automatically handles this

### GPU Not Detected

Ensure:
1. NVIDIA drivers are installed on host
2. `nvidia-docker2` is installed
3. Docker daemon is restarted after nvidia-docker installation

## What's Installed

Minimal packages only:
- **build-essential**: gcc, g++, make
- **cmake**: Build system
- **vim**: Text editor
- **git**: Version control
- **CUDA toolkit**: nvcc, libraries, headers

No extra utilities like nano, valgrind, htop, tmux, etc. - just the bare essentials for CUDA development.
