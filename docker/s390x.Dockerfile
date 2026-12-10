# SGLang CPU image for IBM Z (s390x). Build on an s390x host:
#   docker build -f docker/s390x.Dockerfile -t sglang-cpu:s390x .
FROM ubuntu:24.04
SHELL ["/bin/bash", "-c"]

ARG SGLANG_REPO=https://github.com/sgl-project/sglang.git
ARG VER_SGLANG=main

# Several dependencies ship no s390x wheel and build from source here:
# libssl-dev for grpcio, libjpeg-dev and libpng-dev for torchvision.
# The s390x torch wheel links the system OpenBLAS (libopenblas0).
RUN apt-get update && \
    apt-get full-upgrade -y && \
    DEBIAN_FRONTEND=noninteractive apt-get install --no-install-recommends -y \
    ca-certificates \
    git \
    curl \
    wget \
    vim \
    gcc \
    g++ \
    make \
    cmake \
    pkg-config \
    libssl-dev \
    libsqlite3-dev \
    libjpeg-dev \
    libpng-dev \
    libsndfile1 \
    libnuma-dev \
    libopenblas0 \
    numactl && \
    rm -rf /var/lib/apt/lists/*

# Rust compiles the sdists of Rust-based dependencies (e.g. orjson) with no s390x wheel.
ENV RUSTUP_HOME=/usr/local/rustup \
    CARGO_HOME=/usr/local/cargo \
    PATH=/usr/local/cargo/bin:$PATH
RUN curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | \
    sh -s -- -y --profile minimal --default-toolchain stable

WORKDIR /opt

ENV UV_PYTHON_INSTALL_DIR=/usr/local/share/uv/python
RUN curl -LsSf https://astral.sh/uv/install.sh | sh && \
    mv /root/.local/bin/uv /root/.local/bin/uvx /usr/local/bin/ && \
    uv venv --python 3.12

# Activate the venv through ENV so podman's default OCI format, which ignores SHELL, works too.
ENV VIRTUAL_ENV=/opt/.venv \
    PATH="/opt/.venv/bin:$PATH"
# Only resolve PyTorch packages from the CPU wheel index.
ENV UV_TORCH_BACKEND=cpu
# grpcio's bundled BoringSSL has no s390x target.
ENV GRPC_PYTHON_BUILD_SYSTEM_OPENSSL=1

# torchvision has no s390x wheel: build the version pyproject_cpu.toml pins against its torch.
# xgrammar builds with -flto=auto -Werror, and GCC's LTO link fails -Werror=odr on s390x.
WORKDIR /sgl-workspace
RUN git clone "${SGLANG_REPO}" sglang && \
    cd sglang && \
    git fetch origin "${VER_SGLANG}" && \
    git checkout --detach FETCH_HEAD && \
    cd python && \
    cp pyproject_cpu.toml pyproject.toml && \
    torch_version=$(sed -n 's/^ *"torch==\([^"]*\)",$/\1/p' pyproject.toml) && \
    vision_version=$(sed -n 's/^ *"torchvision==\([^"]*\)",$/\1/p' pyproject.toml) && \
    uv pip install "torch==${torch_version}" setuptools wheel && \
    BUILD_VERSION="${vision_version}" uv pip install --no-build-isolation \
        "torchvision @ git+https://github.com/pytorch/vision.git@v${vision_version}" && \
    CXXFLAGS=-fno-lto uv pip install . && \
    rm -rf /root/.cache

RUN echo 'source /opt/.venv/bin/activate' >> /root/.bashrc

WORKDIR /sgl-workspace/sglang
