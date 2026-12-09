# Build from a public CUDA development image, not the lab's OFERA image.
FROM nvidia/cuda:11.8.0-cudnn8-devel-ubuntu22.04
ARG DEBIAN_FRONTEND=noninteractive
ARG CUDA_ARCH_LIST=8.6
ENV VIRTUAL_ENV=/opt/ofera-venv
ENV PATH=/opt/ofera-venv/bin:$PATH \
    CUDA_HOME=/usr/local/cuda \
    TORCH_CUDA_ARCH_LIST=${CUDA_ARCH_LIST} \
    FORCE_CUDA=1 MAX_JOBS=4 \
    PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.10 python3.10-dev python3.10-venv build-essential cmake ninja-build \
    git curl ca-certificates ffmpeg pkg-config libgl1 libglib2.0-0 libegl1 \
    libglvnd-dev libeigen3-dev libgl1-mesa-dev libopengl0 \
    && rm -rf /var/lib/apt/lists/* \
    && python3.10 -m venv "$VIRTUAL_ENV"
RUN python -m pip --timeout 120 install pip==24.0 setuptools==69.5.1 wheel==0.43.0 \
    && python -m pip --timeout 120 install torch==2.1.2+cu118 torchvision==0.16.2+cu118 torchaudio==2.1.2+cu118 \
       --index-url https://download.pytorch.org/whl/cu118
COPY docker/requirements.txt /opt/ofera-training/requirements.txt
RUN python -m pip install -r /opt/ofera-training/requirements.txt
# Build extensions only in an image-owned copy. Repository sources stay untouched.
COPY FateAvatar /opt/ofera-training/FateAvatar
RUN python -m pip install --no-build-isolation /opt/ofera-training/FateAvatar/submodules/simple-knn \
    && python -m pip install --no-build-isolation /opt/ofera-training/FateAvatar/submodules/diff-gaussian-rasterization \
    && python -m pip install --no-build-isolation /opt/ofera-training/FateAvatar/submodules/nvdiffrast
RUN git clone --depth 1 --branch v0.7.7 https://github.com/facebookresearch/pytorch3d.git /tmp/pytorch3d \
    && git -C /tmp/pytorch3d rev-parse HEAD > /opt/ofera-training/pytorch3d.commit \
    && python -m pip install --no-build-isolation /tmp/pytorch3d \
    && rm -rf /tmp/pytorch3d
RUN cd /opt/ofera-training/FateAvatar/submodules/3DDFA_V2 && bash build.sh
RUN python -m pip check \
    && python -m pip freeze > /opt/ofera-training/installed.freeze.txt \
    && python -c "import torch, pytorch3d, simple_knn._C, diff_gaussian_rasterization, nvdiffrast.torch; print('training imports OK', torch.__version__)"
WORKDIR /work
CMD ["bash"]
