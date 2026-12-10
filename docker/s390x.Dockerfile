FROM ubuntu:24.04 AS base

# Several dependencies ship no s390x wheel and build from source here:
# libssl-dev for grpcio, libjpeg-dev and libpng-dev for torchvision, libxml2-dev and libxslt1-dev for lxml.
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
    libxml2-dev \
    libxslt1-dev \
    libsndfile1 \
    libnuma-dev \
    libopenblas0 \
    numactl && \
    rm -rf /var/lib/apt/lists/*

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
# BoringSSL has no s390x target (grpc/grpc#27881); drop once grpcio ships s390x wheels.
ENV GRPC_PYTHON_BUILD_SYSTEM_OPENSSL=1

# pyarrow (needed by datasets) has no s390x wheel and its sdist needs Arrow C++ of the same version:
# build both here and keep only the wheel, which bundles the Arrow libraries.
FROM base AS pyarrow
ARG ARROW_VERSION=26.0.1
WORKDIR /tmp
RUN apt-get update && \
    DEBIAN_FRONTEND=noninteractive apt-get install --no-install-recommends -y ninja-build && \
    rm -rf /var/lib/apt/lists/* && \
    git clone --depth 1 --branch "apache-arrow-${ARROW_VERSION}" https://github.com/apache/arrow.git && \
    cmake -S arrow/cpp -B arrow/build -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_INSTALL_PREFIX=/opt/arrow \
        -DCMAKE_INSTALL_LIBDIR=lib \
        -DARROW_DEPENDENCY_SOURCE=BUNDLED \
        -DARROW_BUILD_STATIC=OFF \
        -DARROW_JEMALLOC=OFF \
        -DARROW_MIMALLOC=OFF \
        -DARROW_ACERO=ON \
        -DARROW_COMPUTE=ON \
        -DARROW_CSV=ON \
        -DARROW_DATASET=ON \
        -DARROW_FILESYSTEM=ON \
        -DARROW_JSON=ON \
        -DARROW_PARQUET=ON \
        -DARROW_WITH_BROTLI=ON \
        -DARROW_WITH_BZ2=ON \
        -DARROW_WITH_LZ4=ON \
        -DARROW_WITH_SNAPPY=ON \
        -DARROW_WITH_ZLIB=ON \
        -DARROW_WITH_ZSTD=ON && \
    cmake --build arrow/build && \
    cmake --install arrow/build
# CMAKE_ARGS rather than -C, which uv would also pass to build dependencies that use other backends.
RUN curl -LsSfO "https://files.pythonhosted.org/packages/source/p/pyarrow/pyarrow-${ARROW_VERSION}.tar.gz" && \
    CMAKE_PREFIX_PATH=/opt/arrow CMAKE_ARGS=-DPYARROW_BUNDLE_ARROW_CPP=ON \
        uv build --wheel --out-dir /wheels "pyarrow-${ARROW_VERSION}.tar.gz"

FROM base
ARG SGLANG_REPO=https://github.com/sgl-project/sglang.git
ARG VER_SGLANG=main

# Rust compiles the sdists of Rust-based dependencies (e.g. orjson) with no s390x wheel;
# it is removed once sglang is installed.
ENV RUSTUP_HOME=/usr/local/rustup \
    CARGO_HOME=/usr/local/cargo \
    PATH=/usr/local/cargo/bin:$PATH
RUN curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | \
    sh -s -- -y --profile minimal --default-toolchain stable

# torchvision has no s390x wheel: build the version pyproject_cpu.toml pins against its torch.
# xgrammar's LTO link fails -Werror=odr with GCC on s390x; drop once xgrammar ships s390x wheels.
WORKDIR /sgl-workspace
RUN --mount=type=bind,from=pyarrow,source=/wheels,target=/wheels \
    git clone "${SGLANG_REPO}" sglang && \
    cd sglang && \
    git fetch origin "${VER_SGLANG}" && \
    git checkout --detach FETCH_HEAD && \
    cd python && \
    cp pyproject_cpu.toml pyproject.toml && \
    torch_version=$(sed -n 's/^ *"torch==\([^"]*\)",$/\1/p' pyproject.toml) && \
    vision_version=$(sed -n 's/^ *"torchvision==\([^"]*\)",$/\1/p' pyproject.toml) && \
    uv pip install "torch==${torch_version}" setuptools wheel && \
    BUILD_VERSION="${vision_version}" uv pip install --no-build-isolation --no-deps \
        "torchvision @ git+https://github.com/pytorch/vision.git@v${vision_version}" && \
    uv pip install /wheels/pyarrow-*.whl && \
    CXXFLAGS=-fno-lto uv pip install . && \
    rustup self uninstall -y && \
    rm -rf /root/.cache

RUN echo 'source /opt/.venv/bin/activate' >> /root/.bashrc

WORKDIR /sgl-workspace/sglang
