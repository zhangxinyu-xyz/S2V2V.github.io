#!/bin/bash
# Creates the conda env "s2v2v" (tested on an RTX 5090 and an A100, CUDA 12.8).
# For other GPUs any recent torch works; results then match the paper in content but not bit for bit.
set -e
# Non-interactive shells often lack `conda` on PATH: set CONDA_BASE (e.g. ~/anaconda3) in that case.
CONDA_BASE=${CONDA_BASE:-$(conda info --base 2>/dev/null || true)}
[ -f "$CONDA_BASE/etc/profile.d/conda.sh" ] || { echo "conda not found: set CONDA_BASE" >&2; exit 1; }
source "$CONDA_BASE/etc/profile.d/conda.sh"
conda create -n s2v2v python=3.10 -y
conda activate s2v2v
pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
# transformers must be < 4.35: newer versions build the CLIP text encoder without the default random initialisation,
# which shifts the random stream, so a seed gives a different initial noise. Its tokenizers pin requires
# huggingface_hub < 0.18, too old for the bundled diffusers; only the slow CLIPTokenizer is used, so skip the resolver.
pip install --no-deps "transformers==4.34.1" "tokenizers==0.14.1"
python -c "import torch, transformers; print(torch.__version__, torch.cuda.is_available(), transformers.__version__)"
