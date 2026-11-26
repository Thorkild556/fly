#!/usr/bin/env bash
# setup-remote.sh: set up this repo on a Linux server with NVIDIA GPUs.
#
#     git clone --recurse-submodules -b tests/thorkild <this repo> fly && cd fly && bash setup-remote.sh
#
# It creates .venv (the path all commands in the scripts use), installs
# requirements.txt (the CUDA 12 package set from the fly repo, torch
# 2.11), checks that PyTorch sees the GPUs and runs a short smoke test of
# every algorithm on each GPU.  Needs an NVIDIA driver that supports
# CUDA 12.6 (nvidia-smi shows "CUDA Version: 12.6" or higher); it never
# touches the driver or anything outside this folder.
#
# torch comes from PyTorch's CUDA 12.6 index: the torch 2.11 wheel on PyPI
# is built for CUDA 13 and needs driver 580+.  For another CUDA build set
# TORCH_CUDA, e.g. TORCH_CUDA=cu128 bash setup-remote.sh
#
# If conda is available (as on the AU servers, whose rules ask for conda
# or docker), .venv is a conda environment with Python 3.12 created inside
# this folder (conda create -p), so nothing is installed system-wide and
# deleting the folder removes everything.  Otherwise a plain venv from
# $PYTHON (default python3, 3.10+) is used.
set -euo pipefail
cd "$(dirname "$0")"

# The AU servers have conda in /opt/anaconda3 without putting it on PATH.
CONDA=$(command -v conda || ls /opt/anaconda3/bin/conda 2>/dev/null || true)
if [ ! -x .venv/bin/python ]; then
    if [ -n "$CONDA" ]; then
        # conda-forge only: Anaconda's default channel needs a ToS acceptance
        # and its license is restricted for large organisations.
        "$CONDA" create -y -p "$PWD/.venv" -c conda-forge --override-channels python=3.12 pip
    else
        "${PYTHON:-python3}" -m venv .venv
    fi
fi
.venv/bin/python -m pip install --no-cache-dir --upgrade pip
# torch first, from the CUDA index; requirements.txt then accepts it
# (2.11.0+cu126 satisfies torch==2.11.0).
.venv/bin/python -m pip install --no-cache-dir torch==2.11.0 torchvision==0.26.0 \
    --index-url "https://download.pytorch.org/whl/${TORCH_CUDA:-cu126}"
.venv/bin/python -m pip install --no-cache-dir -r requirements.txt

.venv/bin/python - <<'EOF'
import torch
print(f"torch {torch.__version__}, CUDA {torch.version.cuda}")
if not torch.cuda.is_available():
    raise SystemExit("PyTorch does not see a GPU: check nvidia-smi and the driver version")
for i in range(torch.cuda.device_count()):
    p = torch.cuda.get_device_properties(i)
    print(f"  cuda:{i}  {p.name}  {p.total_memory / 1024**3:.0f} GB")
EOF

# 20 training steps per run: checks that everything runs on CUDA (sparse
# matrices included), the accuracies are meaningless.
GPUS=$(.venv/bin/python -c "import torch; print(*range(torch.cuda.device_count()))")
.venv/bin/python run-tests.py --datasets fw-highschool --targets 5 --max-iter 20 \
    --gpus $GPUS --out results-smoke
echo
echo "Setup done.  The smoke-test results are in results-smoke/ (safe to delete)."
