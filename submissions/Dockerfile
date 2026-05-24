FROM pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    OMP_NUM_THREADS=4 \
    AUTOPET_DEVICE=cuda \
    AUTOPET_GATE_THRESHOLD=0.7 \
    AUTOPET_USE_SCRIBBLES=1 \
    AUTOPET_DISABLE_GATE_ON_SCRIBBLES=1 \
    AUTOPET_SCRIBBLE_RADIUS=3 \
    AUTOPET_BACKGROUND_RADIUS=5 \
    AUTOPET_FOREGROUND_ROI_RADIUS=14 \
    AUTOPET_FOREGROUND_PET_PERCENTILE=90 \
    AUTOPET_FOREGROUND_PET_MIN_FRACTION=0.65 \
    AUTOPET_MAX_SCRIBBLE_COMPONENT_VOXELS=4000 \
    AUTOPET_OVERLAP=0.25 \
    AUTOPET_PATCH_SIZE=112,160,128

RUN groupadd -r algorithm && \
    useradd -m --no-log-init -r -g algorithm algorithm && \
    mkdir -p /opt/algorithm /input /output /output/images/tumor-lesion-segmentation && \
    chown -R algorithm:algorithm /opt/algorithm /input /output

USER algorithm
WORKDIR /opt/algorithm
ENV PATH="/home/algorithm/.local/bin:${PATH}" \
    PYTHONPATH="/opt/algorithm"

COPY --chown=algorithm:algorithm submissions/requirements.txt /opt/algorithm/requirements.txt
RUN python -m pip install --user --no-cache-dir -U pip && \
    python -m pip install --user --no-cache-dir -r /opt/algorithm/requirements.txt

COPY --chown=algorithm:algorithm src /opt/algorithm/src
COPY --chown=algorithm:algorithm scripts /opt/algorithm/scripts
COPY --chown=algorithm:algorithm configs /opt/algorithm/configs
COPY --chown=algorithm:algorithm submissions/process.py /opt/algorithm/process.py
COPY --chown=algorithm:algorithm submissions/weights /opt/algorithm/weights
COPY --chown=algorithm:algorithm README.md /opt/algorithm/README.md

ENTRYPOINT ["python", "-m", "process"]
