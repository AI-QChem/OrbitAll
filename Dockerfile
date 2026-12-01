# OrbitAll reproducible image (Linux x86_64; PyTorch 2.7.1 + CUDA 12.6 wheels).
#
# Build:   docker build -t orbitall:latest .
# Run:     docker run --gpus all -it --rm orbitall:latest
# See docker/README.md.

FROM python:3.11-slim-bookworm

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    UV_SYSTEM_PYTHON=1 \
    UV_LINK_MODE=copy \
    UV_NO_CACHE=1

# System packages: xz to extract the vendored g-xtb tarball, git for editable
# installs, libgomp1 is the OpenMP runtime that tblite + torch link against,
# curl to bootstrap uv.
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ca-certificates \
        curl \
        git \
        libgomp1 \
        xz-utils \
    && rm -rf /var/lib/apt/lists/*

# Install uv (single static binary, no Python deps). Pinned for reproducibility.
ARG UV_VERSION=0.5.11
RUN curl -sSL "https://github.com/astral-sh/uv/releases/download/${UV_VERSION}/uv-x86_64-unknown-linux-gnu.tar.gz" \
    | tar -xz -C /usr/local/bin --strip-components=1 uv-x86_64-unknown-linux-gnu/uv \
    && uv --version

# PyTorch + CUDA wheel. Wheel bundles its own CUDA runtime, so the host only
# needs the NVIDIA driver (passed via `--gpus all`).
#
# torch >= 2.7.1 is required: earlier versions ship a broken bundled libgomp
# (generic SONAME = libgomp.so.1) that collides with tblite's own bundled
# libgomp, causing non-deterministic SCF failures and LAPACK aborts. Fixed
# by pytorch/pytorch#150084 (cherry-picked to 2.7.1). See
# the PyTorch issue above for details.
#
# CUDA is cu126 because PyG ships companion wheels for torch-2.7.1 only on
# cu118 / cu126 / cu128. cu126 is the natural match to host driver 550+.
ARG TORCH_VERSION=2.7.1
ARG TORCH_CUDA=cu126

RUN uv pip install --index-url "https://download.pytorch.org/whl/${TORCH_CUDA}" \
        "torch==${TORCH_VERSION}" \
        "torchvision==0.22.1" \
        "torchaudio==${TORCH_VERSION}"

# PyG companion wheels: must match the exact torch+cuda combo above.
RUN uv pip install --find-links "https://data.pyg.org/whl/torch-${TORCH_VERSION}+${TORCH_CUDA}.html" \
        torch-scatter \
        torch-sparse \
        torch-cluster

# tblite (Python bindings + libtblite.so bundled in the manylinux wheel) and
# the rest of the long tail.
COPY docker/requirements.txt /tmp/requirements.txt
RUN uv pip install -r /tmp/requirements.txt \
    && rm /tmp/requirements.txt

# Vendored g-xtb binary. Tarball is the canonical artifact (38 MB,
# SHA256-verified upstream); extract at build time so it isn't duplicated.
COPY third_party/g-xtb/xtb-6.7.1-gxtb-140526-linux-x86_64.tar.xz \
     third_party/g-xtb/xtb-6.7.1-gxtb-140526-linux-x86_64.tar.xz.sha256 \
     /tmp/gxtb/
RUN cd /tmp/gxtb \
    && sha256sum -c xtb-6.7.1-gxtb-140526-linux-x86_64.tar.xz.sha256 \
    && mkdir -p /opt/g-xtb \
    && tar -xJf xtb-6.7.1-gxtb-140526-linux-x86_64.tar.xz -C /opt/g-xtb \
    && rm -rf /tmp/gxtb

ENV PATH=/opt/g-xtb/xtb-6.7.1/bin:$PATH \
    GXTB_BIN_DIR=/opt/g-xtb/xtb-6.7.1/bin \
    LD_LIBRARY_PATH=/opt/g-xtb/xtb-6.7.1/lib

# OrbitAll source, including the vendored torch_gauge (third_party/torch_gauge, GPL-3.0).
WORKDIR /workspace/OrbitAll
COPY . /workspace/OrbitAll

RUN uv pip install -e ./third_party/torch_gauge \
    && uv pip install -e ./src/orbitall/models/equiformer_v2/lib/fairchem-5a7738f9aa80b1a9a7e0ca15e33938b4d2557edd \
    && uv pip install -e ".[dev]"

# Run the install-validation smoke suite. Build fails loudly if any layer is
# broken (missing dep, ABI mismatch, hardcoded path, ...).
RUN pytest --smoke -q tests/smoke

CMD ["bash"]
