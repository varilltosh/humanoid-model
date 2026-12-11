# One image, two humanoid dance-tracking methods on the same G1 model, plus the shared video -> motion front end:
#   SuperMimic (world model + BPTT, fine-tuned from the released e13i checkpoint)
#   dancing_humanoid tracker (unitree_rl_mjlab BeyondMimic PPO tracker) with SuperMimic's domain randomization
# Both train in the SuperMimic venv (mjlab 1.6.0 @ 8bb2bc9, mujoco 3.16, torch 2.14 cu130) and are scored by the same
# eval harness (eval/evaluate.py, dr_v1). GVHMR weights and SMPL/SMPL-X are NOT in the image (licenses): train.sh mounts
# them at run time.
FROM ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics \
    MUJOCO_GL=egl PYOPENGL_PLATFORM=egl \
    UV_NO_SYNC=1 UV_LINK_MODE=copy UV_PYTHON_INSTALL_DIR=/opt/uv-python UV_CACHE_DIR=/tmp/uv-cache \
    UV_RUN_WITH="" \
    PIP_NO_CACHE_DIR=1 PYTHONUNBUFFERED=1 \
    HM=/opt/humanoid_model SM_HOME=/opt/SuperMimic UNITREE_RL_MJLAB=/opt/unitree_rl_mjlab

RUN apt-get update && apt-get install -y --no-install-recommends \
      git curl ca-certificates ffmpeg build-essential \
      libgl1 libegl1 libgles2 libglvnd0 libglib2.0-0 libsm6 libxext6 libxrender1 \
    && rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:0.13.13 /uv /uvx /usr/local/bin/

# ---- SuperMimic (pinned commit, locked deps) + e13i parent checkpoint (release v1.0, sha256-checked)
ARG SM_COMMIT=f8f60d7
RUN git clone https://github.com/NJU-R-L-Group-Embodied-Lab/SuperMimic-Repro-Sim2Real $SM_HOME \
    && cd $SM_HOME && git checkout $SM_COMMIT \
    && uv sync --frozen --no-dev \
    && uv pip install --python .venv/bin/python onnxruntime==1.23.2 onnx \
    && rm -rf $UV_CACHE_DIR
RUN mkdir -p $SM_HOME/deploy_artifacts && cd /tmp \
    && curl -fsSL -o e13i.tgz https://github.com/NJU-R-L-Group-Embodied-Lab/SuperMimic-Repro-Sim2Real/releases/download/v1.0/e13i_0291000.tar.gz \
    && echo "2aa3f4ca81d7a2e4cdf357d9a3b60d6809fd7d87e0db3005cad55d3ef22709fa  e13i.tgz" | sha256sum -c - \
    && tar -xzf e13i.tgz -C $SM_HOME/deploy_artifacts --exclude='._*' --warning=no-unknown-keyword && rm e13i.tgz

# ---- dancing_humanoid trainer: unitree_rl_mjlab (pinned; runs in the SuperMimic venv, not installed)
ARG UNITREE_COMMIT=f954f6e
RUN git clone https://github.com/unitreerobotics/unitree_rl_mjlab $UNITREE_RL_MJLAB \
    && cd $UNITREE_RL_MJLAB && git checkout $UNITREE_COMMIT

# ---- GVHMR (video -> world-frame SMPL-X), py3.10 venv, its documented pip install
ARG GVHMR_COMMIT=ee960bb6e2ea2d381aa97f08e9b71ef320b624b1
RUN git clone https://github.com/zju3dv/GVHMR /opt/GVHMR && cd /opt/GVHMR && git checkout $GVHMR_COMMIT \
    && sed -i '/^from turtle import forward$/d' hmr4d/utils/body_model/body_model.py \
    && uv venv --seed --python 3.10 /opt/venvs/gvhmr \
    && /opt/venvs/gvhmr/bin/python -m pip install numpy==1.23.5 cython setuptools wheel \
    && /opt/venvs/gvhmr/bin/python -m pip install --no-build-isolation chumpy cython_bbox \
    && /opt/venvs/gvhmr/bin/python -m pip install -r requirements.txt \
    && /opt/venvs/gvhmr/bin/python -m pip install -e . \
    && rm -rf $UV_CACHE_DIR /root/.cache

# ---- GMR (SMPL-X -> G1 retarget): its uv.lock pins, but CPU torch (retargeting does not need CUDA)
ARG GMR_COMMIT=25f56db79ac411258b377b6d4ccba0c8ff3372ac
RUN git clone https://github.com/YanjieZe/GMR /opt/GMR && cd /opt/GMR && git checkout $GMR_COMMIT \
    && uv export --frozen --no-hashes --no-emit-project -o /tmp/gmr_req.txt \
    && grep -viE "^(torch|triton|nvidia-|cuda-)" /tmp/gmr_req.txt > /tmp/gmr_req_cpu.txt \
    && uv venv --python 3.13 .venv \
    && uv pip install --python .venv/bin/python torch==2.14.0 --index-url https://download.pytorch.org/whl/cpu \
    && uv pip install --python .venv/bin/python -r /tmp/gmr_req_cpu.txt \
    && uv pip install --python .venv/bin/python --no-deps -e . \
    && rm -rf $UV_CACHE_DIR /tmp/gmr_req*.txt

# gdown: first-run download of the GVHMR weights (pipeline/fetch_gvhmr_weights.sh)
RUN /opt/venvs/gvhmr/bin/python -m pip install gdown==5.2.0

# ---- this project (eval harness, tracker variant, pipeline) + SuperMimic competition scripts
COPY eval $HM/eval
COPY tracker $HM/tracker
COPY pipeline $HM/pipeline
COPY supermimic_overlay/comp/ $SM_HOME/comp/
# run as the host user (train.sh passes --user): the pipeline writes links/outputs under these folders
# (only folders/links that are written; never chmod -R a venv: that would copy it into a new layer)
RUN chmod +x $HM/pipeline/*.sh $SM_HOME/comp/*.sh \
    && rm -rf $UNITREE_RL_MJLAB/logs $SM_HOME/data \
    && mkdir -p /opt/GVHMR/inputs/checkpoints /opt/GMR/assets/body_models $SM_HOME/comp/results $SM_HOME/work \
               $SM_HOME/deploy_artifacts/clips $SM_HOME/deploy_artifacts/ckpts /tmp/home \
    && chmod a+rwx $SM_HOME $SM_HOME/comp $SM_HOME/comp/results $SM_HOME/work $SM_HOME/deploy_artifacts \
               $SM_HOME/deploy_artifacts/clips $SM_HOME/deploy_artifacts/ckpts $UNITREE_RL_MJLAB /opt/GVHMR \
               /opt/GVHMR/inputs /opt/GVHMR/inputs/checkpoints /opt/GMR/assets/body_models /tmp/home
ENV HOME=/tmp/home

WORKDIR $HM
ENTRYPOINT ["/opt/humanoid_model/pipeline/entrypoint.sh"]
CMD ["bash"]
