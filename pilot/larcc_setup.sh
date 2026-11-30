#!/bin/bash
# =============================================================================
# One-time LARCC setup for the Patcher pilot. Run from the repo root on the
# login node (downloads only, no heavy compute):
#   bash pilot/larcc_setup.sh
# Steps: conda env -> Hugging Face login check -> pre-download model + datasets
#        -> 2-minute GPU test job (also checks internet on compute nodes).
# =============================================================================
set -euo pipefail

module load miniforge3/24.3.0-0-gcc-11.5.0-wkw4vym
export HF_HOME="$HOME/hf_cache"
mkdir -p "$HF_HOME" logs

# ---- 1. Conda env "patch" -----------------------------------------------------
# environment.yml pins build strings from Anaconda's 'defaults' channel, which
# often fail to resolve under Miniforge. So: create Python 3.12 from conda-forge,
# then pip-install the exact pinned pip packages from environment.yml.
if ! conda env list | grep -qE '^patch\s'; then
  conda create -y -n patch python=3.12
fi
# shellcheck disable=SC1091
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate patch

# human-eval==1.0 is not on PyPI (only 1.0.3) and Patcher's code never imports it,
# so it is skipped.
awk '/- pip:/{f=1;next} f && /^ *- /{sub(/^ *- /,""); print}' environment.yml \
  | grep -v '^human-eval' > /tmp/patch_requirements_$USER.txt
pip install --extra-index-url https://download.pytorch.org/whl/cu124 \
  -r /tmp/patch_requirements_$USER.txt
python -c "import torch, transformers, peft; print('torch', torch.__version__, '| transformers', transformers.__version__, '| peft', peft.__version__)"

# ---- 2. Hugging Face login (Llama-3.1-8B-Instruct is gated) -------------------
if ! python -c "from huggingface_hub import whoami; whoami()" >/dev/null 2>&1; then
  echo ">>> Not logged in to Hugging Face. Accept the Llama-3.1 license on its model page,"
  echo ">>> create a read token at huggingface.co/settings/tokens, then run:"
  echo ">>>     export HF_HOME=\$HOME/hf_cache && conda activate patch && huggingface-cli login"
  echo ">>> and re-run this script."
  exit 1
fi

# ---- 3. Pre-download model and datasets into $HF_HOME -------------------------
python - <<'EOF'
from huggingface_hub import snapshot_download
from datasets import load_dataset
snapshot_download("meta-llama/Llama-3.1-8B-Instruct",
                  allow_patterns=["*.json", "*.safetensors", "tokenizer*"])
load_dataset("glue", "sst2", split="train")
load_dataset("glue", "sst2", split="validation")
load_dataset("PKU-Alignment/BeaverTails", split="30k_train")
print("Downloads complete.")
EOF

# ---- 4. Short GPU test job ----------------------------------------------------
srun --partition=gpu --nodes=1 --ntasks-per-node=1 --gpus-per-task=1 \
     --cpus-per-task=4 --mem=16G --time=00:05:00 \
     bash -c 'source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate patch;
              python -c "import torch; print(\"CUDA:\", torch.cuda.is_available(), torch.cuda.get_device_name(0))";
              if curl -s -m 10 -o /dev/null https://huggingface.co; then
                echo "Compute node internet: YES (submit normally)";
              else
                echo "Compute node internet: NO (submit with OFFLINE=1)"; fi'
