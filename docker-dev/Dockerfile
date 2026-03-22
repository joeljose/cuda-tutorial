# ——————————————————————————————
# Base image - CUDA 12.2 with development tools
# ——————————————————————————————
FROM nvidia/cuda:12.2.0-devel-ubuntu22.04

# ——————————————————————————————
# Noninteractive install, set timezone
# ——————————————————————————————
ENV DEBIAN_FRONTEND=noninteractive
ENV TZ=America/New_York

# ——————————————————————————————
# Build-time args for your host IDs
# ——————————————————————————————
ARG USER_ID
ARG GROUP_ID
ARG USER_NAME

# ——————————————————————————————
# Install minimal development tools
# ——————————————————————————————
USER root

RUN apt-get update && \
    apt-get install -y --no-install-recommends \
      build-essential \
      cmake \
      vim \
      git \
      ca-certificates && \
    apt-get clean && \
    rm -rf /var/lib/apt/lists/*

# ——————————————————————————————
# Create group & user matching host's IDs
# ——————————————————————————————
RUN groupadd --gid ${GROUP_ID} ${USER_NAME} && \
    useradd --uid ${USER_ID} --gid ${GROUP_ID} \
      --create-home --home-dir /home/${USER_NAME} \
      --shell /bin/bash ${USER_NAME}

# ——————————————————————————————
# Append Docker container prompt configuration
# ——————————————————————————————
RUN echo '# Docker container prompt: colored segments' >> /home/${USER_NAME}/.bashrc && \
    echo 'if [ -f /.dockerenv ]; then' >> /home/${USER_NAME}/.bashrc && \
    echo '  PS1='"'"'\[\e[32m\][\u@\h]\[\e[0m\]'"'"'' >> /home/${USER_NAME}/.bashrc && \
    echo '  PS1+="\[\e[36m\][🐳->${CONTAINER_NAME:-container}]\[\e[0m\]"' >> /home/${USER_NAME}/.bashrc && \
    echo '  PS1+="\[\e[33m\][\A]\[\e[0m\]"' >> /home/${USER_NAME}/.bashrc && \
    echo '  PS1+="\[\e[34m\][\w]\[\e[0m\]"' >> /home/${USER_NAME}/.bashrc && \
    echo '  PS1+='"'"'$ '"'"'' >> /home/${USER_NAME}/.bashrc && \
    echo 'fi' >> /home/${USER_NAME}/.bashrc

# ——————————————————————————————
# Set CUDA environment variables
# ——————————————————————————————
ENV CUDA_HOME=/usr/local/cuda
ENV PATH=$CUDA_HOME/bin:$PATH
ENV LD_LIBRARY_PATH=$CUDA_HOME/lib64:$LD_LIBRARY_PATH

# ——————————————————————————————
# Set working directory and switch to user
# ——————————————————————————————
WORKDIR /home/${USER_NAME}
USER ${USER_NAME}

# ——————————————————————————————
# Default command
# ——————————————————————————————
CMD ["bash"]

# ——————————————————————————————
# Metadata
# ——————————————————————————————
LABEL org.opencontainers.image.version="1.0.0" \
      org.opencontainers.image.description="Minimal CUDA 12.2 development environment"
