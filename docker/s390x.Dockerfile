# SGLang CPU image for IBM Z (s390x). Modelled on vLLM's docker/Dockerfile.s390x.
ARG BASE_UBI_IMAGE_TAG=9.6
ARG PYTHON_VERSION=3.12
FROM registry.access.redhat.com/ubi9/ubi-minimal:${BASE_UBI_IMAGE_TAG} AS base
ARG PYTHON_VERSION

ENV LANG=C.UTF-8 \
    LC_ALL=C.UTF-8

RUN microdnf install -y \
    which procps findutils tar git gcc-toolset-14 gcc-toolset-14-binutils patch zlib-devel \
    libjpeg-turbo-devel libpng-devel openssl-devel openblas-devel cmake libsndfile \
    python${PYTHON_VERSION}-devel python${PYTHON_VERSION}-pip && \
    microdnf clean all

ENV PATH=/opt/rh/gcc-toolset-14/root/usr/bin:/usr/local/bin:/usr/bin:/bin \
    LD_LIBRARY_PATH=/opt/rh/gcc-toolset-14/root/usr/lib64:/usr/local/lib:/usr/lib64

ENV VIRTUAL_ENV=/opt/.venv
RUN python${PYTHON_VERSION} -m venv $VIRTUAL_ENV && \
    $VIRTUAL_ENV/bin/pip install --no-cache -U pip uv
ENV PATH="$VIRTUAL_ENV/bin:$PATH" \
    UV_EXTRA_INDEX_URL=https://download.pytorch.org/whl/cpu \
    UV_INDEX_STRATEGY=unsafe-best-match \
    UV_LINK_MODE=copy

FROM base AS rust
ENV CARGO_HOME=/root/.cargo \
    RUSTUP_HOME=/root/.rustup
RUN curl https://sh.rustup.rs -sSf | sh -s -- -y --default-toolchain stable

# No s390x torchvision wheel on PyPI or the PyTorch index.
FROM base AS torch-vision
ARG TORCH_VERSION=2.14.0
ARG TORCH_VISION_VERSION=v0.29.0
WORKDIR /tmp
RUN --mount=type=cache,target=/root/.cache/uv \
    git clone --depth 1 --branch ${TORCH_VISION_VERSION} https://github.com/pytorch/vision.git && \
    cd vision && \
    uv pip install torch==${TORCH_VERSION} setuptools wheel && \
    python setup.py bdist_wheel

FROM base AS sglang
ARG SGLANG_REPO=https://github.com/sgl-project/sglang.git
ARG VER_SGLANG=main
ENV CARGO_HOME=/root/.cargo \
    RUSTUP_HOME=/root/.rustup
ENV PATH="$CARGO_HOME/bin:$PATH"
# grpcio's bundled BoringSSL has no s390x target; build against the system OpenSSL.
ENV GRPC_PYTHON_BUILD_SYSTEM_OPENSSL=1

WORKDIR /sgl-workspace
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,from=rust,source=/root/.cargo,target=/root/.cargo,rw \
    --mount=type=bind,from=rust,source=/root/.rustup,target=/root/.rustup,rw \
    --mount=type=bind,from=torch-vision,source=/tmp/vision/dist,target=/tmp/vision-wheels \
    git clone "${SGLANG_REPO}" sglang && \
    cd sglang && \
    git fetch origin "${VER_SGLANG}" && \
    git checkout --detach FETCH_HEAD && \
    cd python && \
    cp pyproject_cpu.toml pyproject.toml && \
    uv pip install /tmp/vision-wheels/*.whl && \
    # xgrammar builds with -flto=auto -Werror; GCC's LTO link fails -Werror=odr on s390x.
    CXXFLAGS=-fno-lto uv pip install .

ENV SGLANG_USE_CPU_ENGINE=1
RUN echo 'source /opt/.venv/bin/activate' >> /root/.bashrc

WORKDIR /sgl-workspace/sglang
