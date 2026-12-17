# Multi-FinGAN: Generative Coarse-To-Fine Sampling of Multi-Finger Grasps (ICRA 2021),
# replication image.
#
# Build:
#   docker build --progress=plain -t osrr/aalto-intelligent-robotics__multi-fingan:demo .
# Demo (short training run, then the paper's simulation experiment on the EGAD! objects
# and the GraspIt! baseline grasps, 1 view x 110 grasps per object; ~25 min on an RTX 3080 Laptop):
#   docker run --rm --gpus all --shm-size=8g --memory=20g osrr/aalto-intelligent-robotics__multi-fingan:demo
# Longer schedule (paper and train.py default: 400+400 epochs), keeping checkpoints and
# results on the host (the mount must be writable by uid 1000):
#   docker run --rm --gpus all --shm-size=8g -v $PWD/out:/out -e OUT_DIR=/out \
#     -e EPOCHS_NO_DECAY=400 -e EPOCHS_DECAY=400 -e TEST_SETS="egad ycb" \
#     osrr/aalto-intelligent-robotics__multi-fingan:demo
# Other variables: BATCH_SIZE (default 50; the paper's 100 needs more than 16 GB of GPU memory),
# NUM_GRASPS (default 110 as in the paper), NUM_VIEWS (test viewpoints per object, default 1; paper 5),
# MFG_JOBS (joblib workers for test.py's intersection volumes, default 6; upstream uses 24,
# which needs > 20 GB RAM), TRAIN_ARGS (extra train.py flags). Recommended: --memory=20g.
#
# Notes: the code targets Python 3.6 / torch 1.5 (CUDA 10), which has no kernels for Ampere
# GPUs, so this image uses torch 1.10 + CUDA 11.3. Kaolin v0.1 (needed only for its Neural
# Mesh Renderer, which renders the synthetic input images) does not build as a whole against
# torch 1.10, so the builder stage packages only that renderer from the v0.1 sources.
# mayavi (used only for TensorBoard images) no longer builds; docker/mpl_plots.py replaces it.
# Data (YCB/EGAD! meshes, GraspIt! training and test grasps, ~500 MB) is baked into the image.

FROM pytorch/pytorch:1.10.0-cuda11.3-cudnn8-devel AS kaolin-nmr
ENV DEBIAN_FRONTEND=noninteractive
# The NVIDIA CUDA apt repository in this image is signed with a rotated (expired) key, and
# nothing is needed from it: drop it before apt-get update.
RUN rm -f /etc/apt/sources.list.d/cuda*.list /etc/apt/sources.list.d/nvidia-ml*.list \
    && apt-get update && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/*
COPY docker/kaolin_nmr /build/src
RUN git clone --depth 1 -b v0.1 https://github.com/NVIDIAGameWorks/kaolin.git /build/kaolin-v0.1 \
    && mkdir -p /build/pkg/kaolin/graphics/nmr/cuda \
    && cp /build/src/setup.py /build/pkg/ \
    && cp /build/src/kaolin_init.py /build/pkg/kaolin/__init__.py \
    && cp /build/src/graphics_init.py /build/pkg/kaolin/graphics/__init__.py \
    && cp /build/kaolin-v0.1/LICENSE /build/pkg/kaolin/LICENSE \
    && cp /build/kaolin-v0.1/kaolin/graphics/NeuralMeshRenderer.py /build/pkg/kaolin/graphics/ \
    && cp /build/kaolin-v0.1/kaolin/graphics/nmr/*.py /build/pkg/kaolin/graphics/nmr/ \
    && cp /build/kaolin-v0.1/kaolin/graphics/nmr/cuda/* /build/pkg/kaolin/graphics/nmr/cuda/ \
    && cd /build/pkg \
    && TORCH_CUDA_ARCH_LIST="6.1;7.0;7.5;8.0;8.6+PTX" python setup.py bdist_wheel

FROM pytorch/pytorch:1.10.0-cuda11.3-cudnn8-runtime

ENV DEBIAN_FRONTEND=noninteractive LANG=C.UTF-8 LC_ALL=C.UTF-8
RUN rm -f /etc/apt/sources.list.d/cuda*.list /etc/apt/sources.list.d/nvidia-ml*.list \
    && apt-get update && apt-get install -y --no-install-recommends \
        build-essential git curl unzip \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir \
        easydict==1.9 pyquaternion==0.9.5 pandas==1.3.5 trimesh==3.6.30 joblib==1.1.0 \
        numpy-quaternion==2022.4.3 Pillow==9.5.0 PyYAML==6.0.1 tensorboardX==2.6 \
        scipy==1.7.3 cvxopt==1.3.0 cvxpy==1.2.3 diffcp==1.0.21 cvxpylayers==0.1.5 \
        rtree==1.0.1 matplotlib==3.5.3 "protobuf<4"

COPY --from=kaolin-nmr /build/pkg/dist/*.whl /tmp/wheels/
RUN pip install --no-cache-dir --no-deps /tmp/wheels/*.whl && rm -rf /tmp/wheels

# Differentiable Barrett hand kinematics layer (separate repository, pinned commit)
RUN git clone https://github.com/aalto-intelligent-robotics/pytorch_barrett_hand_forward_kinematics_layer.git /opt/barrett \
    && git -C /opt/barrett checkout 732a8b6 \
    && pip install --no-cache-dir /opt/barrett

# Data and ImageNet ResNet-50 weights, fetched before the code is copied so that code
# changes do not download them again.
RUN useradd -m -u 1000 mfg && mkdir -p /mfg/data && chown mfg:mfg /mfg /mfg/data
COPY --chown=mfg:mfg docker/fetch_data.sh /mfg/docker/fetch_data.sh
USER mfg
RUN /mfg/docker/fetch_data.sh /mfg/data \
    && python -c "import torchvision; torchvision.models.resnet50(pretrained=True)"
WORKDIR /mfg
COPY --chown=mfg:mfg . /mfg

ENV MFG_ROOT=/mfg MPLBACKEND=Agg
CMD ["bash", "/mfg/docker/run_demo.sh"]
