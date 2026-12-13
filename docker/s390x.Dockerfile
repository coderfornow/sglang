FROM registry.access.redhat.com/ubi10/ubi-minimal:10.2 AS base

ARG SGLANG_REPO=https://github.com/sgl-project/sglang.git
ARG VER_SGLANG=main

# Runtime packages only; build tools go in the stages below.
# GCC 14 (the RHEL 10 default) and the openssl CLI are needed by torch.compile: GCC 13 rejects
# torch's s390x vector header. The s390x torch wheel links libopenblas.so.0 (openblas-serial).
# libjpeg-turbo, libpng and libxslt are loaded by the pillow, torchvision and lxml builds below.
RUN microdnf install -y --nodocs \
    findutils \
    gcc \
    gcc-c++ \
    git-core \
    gzip \
    libjpeg-turbo \
    libpng \
    libsndfile \
    libxslt \
    numactl \
    openblas-serial \
    openssl \
    tar \
    which && \
    microdnf clean all

WORKDIR /opt

ENV UV_PYTHON_INSTALL_DIR=/usr/local/share/uv/python
RUN curl -LsSf https://astral.sh/uv/install.sh | sh && \
    mv /root/.local/bin/uv /root/.local/bin/uvx /usr/local/bin/ && \
    uv venv --python 3.12

ENV VIRTUAL_ENV=/opt/.venv \
    PATH="/opt/.venv/bin:$PATH"
# Only resolve PyTorch packages from the CPU wheel index.
ENV UV_TORCH_BACKEND=cpu

WORKDIR /sgl-workspace
RUN git clone "${SGLANG_REPO}" sglang && \
    cd sglang && \
    git fetch origin "${VER_SGLANG}" && \
    git checkout --detach FETCH_HEAD

# torchvision has no s390x wheel: build the version pyproject_cpu.toml pins, against its torch.
FROM base AS torchvision
RUN microdnf install -y --nodocs libjpeg-turbo-devel libpng-devel ninja-build && \
    microdnf clean all
RUN cd /sgl-workspace/sglang/python && \
    torch_version=$(sed -n 's/^ *"torch==\([^"]*\)",$/\1/p' pyproject_cpu.toml) && \
    vision_version=$(sed -n 's/^ *"torchvision==\([^"]*\)",$/\1/p' pyproject_cpu.toml) && \
    uv pip install "torch==${torch_version}" numpy setuptools wheel && \
    git clone --depth 1 --branch "v${vision_version}" https://github.com/pytorch/vision.git /tmp/vision && \
    cd /tmp/vision && \
    BUILD_VERSION="${vision_version}" uv build --wheel --no-build-isolation --out-dir /wheels .

# pyarrow (required by datasets) has no s390x wheel and its sdist needs Arrow C++:
# build Arrow C++ and a pyarrow wheel that bundles it.
FROM base AS pyarrow
ARG PYARROW_VERSION=26.0.1
RUN microdnf install -y --nodocs cargo cmake ninja-build && \
    microdnf clean all
RUN git clone --depth 1 --branch "apache-arrow-${PYARROW_VERSION}" https://github.com/apache/arrow.git /tmp/arrow && \
    cmake -S /tmp/arrow/cpp -B /tmp/arrow/cpp/build -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_INSTALL_PREFIX=/opt/arrow \
        -DCMAKE_INSTALL_LIBDIR=lib \
        -DARROW_DEPENDENCY_SOURCE=BUNDLED \
        -DARROW_BUILD_STATIC=OFF \
        -DARROW_COMPUTE=ON \
        -DARROW_CSV=ON \
        -DARROW_DATASET=ON \
        -DARROW_FILESYSTEM=ON \
        -DARROW_JSON=ON \
        -DARROW_PARQUET=ON \
        -DARROW_WITH_LZ4=ON \
        -DARROW_WITH_SNAPPY=ON \
        -DARROW_WITH_ZLIB=ON \
        -DARROW_WITH_ZSTD=ON && \
    cmake --build /tmp/arrow/cpp/build --target install && \
    cd /tmp/arrow/python && \
    CMAKE_PREFIX_PATH=/opt/arrow PYARROW_BUNDLE_ARROW_CPP=ON SETUPTOOLS_SCM_PRETEND_VERSION_FOR_PYARROW="${PYARROW_VERSION}" \
        uv build --wheel --out-dir /wheels .

# Builds the venv. Several dependencies have no s390x wheel and build from source here:
# Rust (tiktoken, orjson, outlines-core, llguidance, openai-harmony, cryptography),
# Fortran and OpenBLAS (scipy), libxml2/libxslt (lxml), libjpeg and zlib (pillow), OpenSSL (grpcio).
FROM base AS build
RUN microdnf install -y --nodocs \
    cargo \
    cmake \
    gcc-gfortran \
    libjpeg-turbo-devel \
    libxml2-devel \
    libxslt-devel \
    make \
    numactl-devel \
    openblas-devel \
    openssl-devel \
    pkgconf-pkg-config \
    zlib-ng-compat-devel && \
    microdnf clean all
# BoringSSL has no s390x target (grpc/grpc#27881); drop once grpcio ships s390x wheels.
ENV GRPC_PYTHON_BUILD_SYSTEM_OPENSSL=1
# xgrammar 0.2.9 fails its GCC 14 LTO link against apache-tvm-ffi 0.1.16 (mlc-ai/xgrammar#1060);
# drop once xgrammar is past 0.2.9.
ENV CXXFLAGS=-fno-lto
RUN --mount=type=bind,from=torchvision,source=/wheels,target=/wheels/torchvision \
    --mount=type=bind,from=pyarrow,source=/wheels,target=/wheels/pyarrow \
    cd /sgl-workspace/sglang/python && \
    cp pyproject_cpu.toml pyproject.toml && \
    uv pip install /wheels/torchvision/torchvision-*.whl /wheels/pyarrow/pyarrow-*.whl .
# The CPU kernel package (VXE GEMM, attention and elementwise ops). Built against the venv's
# torch so the extension matches its ABI.
RUN cd /sgl-workspace/sglang/python/sglang/kernels/aot && \
    cp pyproject_cpu.toml pyproject.toml && \
    uv pip install scikit-build-core wheel && \
    uv pip install --no-build-isolation . && \
    python -c "import torch, sgl_kernel; torch.ops.sgl_kernel.weight_packed_linear"

FROM base
COPY --from=build /opt/.venv /opt/.venv

RUN echo 'source /opt/.venv/bin/activate' >> /root/.bashrc

WORKDIR /sgl-workspace/sglang
