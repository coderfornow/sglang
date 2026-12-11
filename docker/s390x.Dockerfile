FROM registry.access.redhat.com/ubi10/ubi-minimal:10.2 AS base

ARG SGLANG_REPO=https://github.com/sgl-project/sglang.git
ARG VER_SGLANG=main

# GCC 14 (the RHEL 10 default) is needed: GCC 13 rejects torch's s390x vector header,
# which torch.compile builds against. The s390x torch wheel links libopenblas.so.0 (openblas-serial).
RUN microdnf install -y --nodocs \
    cmake \
    findutils \
    gcc \
    gcc-c++ \
    git-core \
    gzip \
    libsndfile \
    make \
    numactl \
    openblas-serial \
    openssl-devel \
    pkgconf-pkg-config \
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
# BoringSSL has no s390x target (grpc/grpc#27881); drop once grpcio ships s390x wheels.
ENV GRPC_PYTHON_BUILD_SYSTEM_OPENSSL=1

WORKDIR /sgl-workspace
RUN git clone "${SGLANG_REPO}" sglang && \
    cd sglang && \
    git fetch origin "${VER_SGLANG}" && \
    git checkout --detach FETCH_HEAD

# torchvision has no s390x wheel: build the version pyproject_cpu.toml pins, against its torch.
FROM base AS torchvision
RUN microdnf install -y --nodocs libjpeg-turbo-devel libpng-devel && \
    microdnf clean all
RUN cd /sgl-workspace/sglang/python && \
    torch_version=$(sed -n 's/^ *"torch==\([^"]*\)",$/\1/p' pyproject_cpu.toml) && \
    vision_version=$(sed -n 's/^ *"torchvision==\([^"]*\)",$/\1/p' pyproject_cpu.toml) && \
    uv pip install "torch==${torch_version}" numpy setuptools wheel && \
    git clone --depth 1 --branch "v${vision_version}" https://github.com/pytorch/vision.git /tmp/vision && \
    cd /tmp/vision && \
    BUILD_VERSION="${vision_version}" uv build --wheel --no-build-isolation --out-dir /wheels .

FROM base
RUN --mount=type=bind,from=torchvision,source=/wheels,target=/wheels \
    cd /sgl-workspace/sglang/python && \
    cp pyproject_cpu.toml pyproject.toml && \
    uv pip install /wheels/torchvision-*.whl . && \
    rm -rf /root/.cache

RUN echo 'source /opt/.venv/bin/activate' >> /root/.bashrc

WORKDIR /sgl-workspace/sglang
