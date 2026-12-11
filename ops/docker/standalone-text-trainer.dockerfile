# Trainer image for the compression tournament. The trainer builds this file with the legacy builder:
# no BuildKit-only syntax. torch is the released 2.8.0 (CUDA 12.8) of the base image and is not reinstalled.
# Base: the official PyTorch runtime image (linux/amd64, 4.29 GB, pushed 2025-08-06; python at /opt/conda/bin);
# "pytorch/" is a trusted base prefix of the validator. The tag was checked on Docker Hub; the digest is recorded here:
# pytorch/pytorch@sha256:417bd75df6365104c283ea4c1651fb3530d9eb5a4c2fafa51943cff2a94e6385
FROM pytorch/pytorch:2.8.0-cuda12.8-cudnn9-runtime

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    HF_DATASETS_OFFLINE=1 \
    TOKENIZERS_PARALLELISM=false

WORKDIR /workspace/quant

COPY requirements/trainer.txt requirements/trainer.txt
RUN python -m pip install --no-cache-dir --require-hashes --no-deps -r requirements/trainer.txt

COPY peras/ peras/
COPY decoder/ decoder/

RUN python -c "import sys, torch, transformers, tokenizers, safetensors, numpy, zstandard, jinja2, peras; assert transformers.__version__ == '5.17.0', transformers.__version__; assert numpy.__version__ == '2.1.3', numpy.__version__; print('python', sys.version.split()[0], 'torch', torch.__version__)"

ENTRYPOINT ["python", "-m", "peras"]
