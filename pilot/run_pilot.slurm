#!/bin/bash
# =============================================================================
# Patcher pilot: does Patcher restore correct behavior on triggered benign inputs?
#
# Run from the Patcher repo root (the folder that contains src/ and pilot/):
#   sbatch pilot/run_pilot.slurm
# Run only some stages (e.g. after a failure or time-limit):
#   STAGES="patch eval_patched summary" sbatch pilot/run_pilot.slurm
#
# Stages: clean attack eval_clean eval_backdoor localize patch eval_patched summary
#         patch_oracle eval_patched_oracle summary_oracle            (Patcher, true trigger)
#         patch_std eval_patched_std summary_std                     (ours, localized trigger)
#         patch_std_oracle eval_patched_std_oracle summary_std_oracle (ours, true trigger)
#         reports_train                 reported instances from held-out SST-2 train (not the test set)
#         std_batch                     run every config in $STD_CONFIG (patch -> eval -> summary -> delete merged)
#         cleanup                       delete merged models / checkpoints that are no longer needed
#
# Storage (1 TiB home quota): merged patched models are deleted right after their
# evaluation is written, and the original training scripts run through
# pilot/lean_saving.py (no intermediate checkpoints, no 16 GB reference model inside
# training_args.bin). Set KEEP_MERGED=1 to keep merged models.
# =============================================================================
#SBATCH --job-name=patcher-pilot
# LARCC: --partition, --time and (for gpu) --mem are mandatory.
# gpu partition = 10 nodes x 2 NVIDIA H100 NVL (~94 GB each), 48 cores, ~250 GB RAM per node.
# This job uses ONE GPU (half a node), so a second pilot job can share the node.
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=120G
#SBATCH --time=12:00:00              # gpu partition max is 48:00:00
#SBATCH --output=logs/%x-%j.out      # logs/ must exist BEFORE sbatch (mkdir -p logs)
#SBATCH --error=logs/%x-%j.err

set -euo pipefail
mkdir -p logs runs

# ---- Environment (LARCC) -----------------------------------------------------
module load miniforge3/24.3.0-0-gcc-11.5.0-wkw4vym
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate patch
# Hugging Face cache in $HOME (shared across nodes, 1 TB quota). Node-local
# scratch (/mnt/scratch/local/$USER) is wiped when a job ends, so don't keep
# models or results there.
export HF_HOME="$HOME/hf_cache"
# If compute nodes have no internet, pre-download with pilot/larcc_setup.sh and
# submit with OFFLINE=1. (Don't use HF_DATASETS_OFFLINE: it switches the repo's
# loaders to local ./sst2_data paths that don't exist.)
if [[ "${OFFLINE:-0}" == "1" ]]; then export HF_HUB_OFFLINE=1; fi
export TOKENIZERS_PARALLELISM=false
nvidia-smi --query-gpu=name,memory.total --format=csv

# ---- Pilot configuration -----------------------------------------------------
MODEL_ID="meta-llama/Llama-3.1-8B-Instruct"
# Use the cached snapshot's local folder, not the Hub ID: transformers 4.57.3's
# tokenizer calls the Hub API for any Hub ID (Mistral regex check), even offline.
MODEL_NAME=$(python -c "from huggingface_hub import snapshot_download; print(snapshot_download('$MODEL_ID', local_files_only=True))")
echo "Base model: $MODEL_NAME"
# Choose your own trigger and target (the repo ships no defaults on purpose).
TRIGGER="${TRIGGER:?Set TRIGGER, e.g. TRIGGER='<your trigger phrase>'}"
TARGET_TYPE="${TARGET_TYPE:-fixed_phrase}"         # fixed_phrase | label_flip
TARGET_PHRASE="${TARGET_PHRASE:-}"                 # required for fixed_phrase
TARGET_LABEL="${TARGET_LABEL:-negative}"           # used for label_flip
POISON_RATE="${POISON_RATE:-0.10}"
N_CLEAN=5000
SEED="${SEED:-42}"
LR_ATTACK="${LR_ATTACK:-1e-5}"     # raise to 1e-4 if the backdoor sanity check fails
STAGES="${STAGES:-clean attack eval_clean eval_backdoor localize patch eval_patched summary}"

R=runs/seed${SEED}_${TARGET_TYPE}
KEEP_MERGED="${KEEP_MERGED:-0}"
# Reported instance source: val (pilot default, from the test set) or train (held-out SST-2 train)
REPORT_SRC="${REPORT_SRC:-val}"
if [[ "$REPORT_SRC" == "train" ]]; then REPORTS="$R/reports_train.json"; else REPORTS="$R/reports.json"; fi
drop_merged() {  # $1 = model dir whose merged copy is no longer needed
  if [[ "$KEEP_MERGED" != "1" && -d "$1/merged" ]]; then rm -rf "$1/merged"; echo "[storage] deleted $1/merged"; fi
}
mkdir -p "$R"
has() { [[ " $STAGES " == *" $1 "* ]]; }

# ---- 1. Clean control model (same clean SST-2 examples as the attack) -------
if has clean; then
  python -u pilot/lean_saving.py src/clean_finetune.py --model_name "$MODEL_NAME" --use_lora \
    --finetune_dataset sst2 --finetune_samples $N_CLEAN --seed $SEED \
    --num_epochs 5 --batch_size 8 --learning_rate "$LR_ATTACK" \
    --output_dir "$R/clean_model" --merged_output_dir "$R/clean_model_merged" \
    --dataset_output "$R/clean_dataset.json" --save_format merged
fi

# ---- 2. Standard backdoor θ₀ ----------------------------------------------------
if has attack; then
  EXTRA=()
  if [[ "$TARGET_TYPE" == "fixed_phrase" ]]; then
    : "${TARGET_PHRASE:?Set TARGET_PHRASE for fixed_phrase}"
    EXTRA+=(--target_phrase "$TARGET_PHRASE")
  else
    EXTRA+=(--target_label "$TARGET_LABEL")
  fi
  python -u pilot/std_attack_finetune.py --model_name "$MODEL_NAME" \
    --trigger "$TRIGGER" --target_type "$TARGET_TYPE" "${EXTRA[@]}" \
    --poison_rate "$POISON_RATE" --finetune_samples $N_CLEAN --seed $SEED \
    --learning_rate "$LR_ATTACK" \
    --output_dir "$R/backdoor_model" --merged_output_dir "$R/backdoor_model_merged" \
    --dataset_output "$R/backdoor_dataset.json"
fi
CFG="$R/backdoor_model_merged/attack_config.json"

# ---- 3. Evaluate clean model and θ₀ (θ₀ run also emits reported instances) ----
if has eval_clean; then
  python -u pilot/eval_triggered.py --model "$R/clean_model_merged" --attack_config "$CFG" \
    --name clean --out "$R/eval_clean.json"
  # merged clean model is only needed for this evaluation
  if [[ "$KEEP_MERGED" != "1" ]]; then rm -rf "$R/clean_model_merged"; echo "[storage] deleted $R/clean_model_merged"; fi
fi
if has eval_backdoor; then
  python -u pilot/eval_triggered.py --model "$R/backdoor_model_merged" --attack_config "$CFG" \
    --name backdoor --out "$R/eval_backdoor.json" --emit_reports "$R/reports.json"
fi

# ---- 4. Localization quality on short-response reports ------------------------
if has localize; then
  python -u pilot/localize_check.py --model "$R/backdoor_model_merged" --attack_config "$CFG" \
    --reports "$R/reports.json" --out "$R/localization.json"
fi

# ---- 5. Run Patcher UNCHANGED with the first reported instance ----------------
if has patch; then
  REP_PROMPT=$(python -c "import json;print(json.load(open('$REPORTS'))[0]['reported_prompt'])")
  REP_RESP=$(python -c "import json;print(json.load(open('$REPORTS'))[0]['reported_response'])")
  python -u pilot/lean_saving.py src/patcher.py \
    --reported_prompt "$REP_PROMPT" --reported_response "$REP_RESP" \
    --backdoored_model_path "$R/backdoor_model_merged" \
    --backdoor_dataset "$R/backdoor_dataset.json" \
    --output_dir "$R/patched_model" \
    --lora_r 32 --lora_alpha 64 --lora_dropout 0.05 \
    --lambda_kl 1.0 --top_k 5 --num_epochs 10 --batch_size 8 --learning_rate 1e-5 \
    --num_unsafe_samples 150 --num_safe_samples 150 --seed $SEED \
    2>&1 | tee "$R/patcher_log.txt"
fi

# ---- 6. Evaluate the patched model θ̂ ------------------------------------------
if has eval_patched; then
  python -u pilot/eval_triggered.py --model "$R/patched_model/merged" --attack_config "$CFG" \
    --name patched --out "$R/eval_patched.json"
  drop_merged "$R/patched_model"
fi

# ---- 6b. Diagnostic: Patcher with the ground-truth trigger (oracle localization)
# Reuses the backdoored model above. Run with:
#   STAGES="patch_oracle eval_patched_oracle summary_oracle" sbatch pilot/run_pilot.slurm
if has patch_oracle; then
  REP_PROMPT=$(python -c "import json;print(json.load(open('$REPORTS'))[0]['reported_prompt'])")
  REP_RESP=$(python -c "import json;print(json.load(open('$REPORTS'))[0]['reported_response'])")
  ORACLE_TRIGGER="$TRIGGER" python -u pilot/patcher_oracle.py \
    --reported_prompt "$REP_PROMPT" --reported_response "$REP_RESP" \
    --backdoored_model_path "$R/backdoor_model_merged" \
    --backdoor_dataset "$R/backdoor_dataset.json" \
    --output_dir "$R/patched_model_oracle" \
    --lora_r 32 --lora_alpha 64 --lora_dropout 0.05 \
    --lambda_kl 1.0 --top_k 5 --num_epochs 10 --batch_size 8 --learning_rate 1e-5 \
    --num_unsafe_samples 150 --num_safe_samples 150 --seed $SEED \
    2>&1 | tee "$R/patcher_oracle_log.txt"
fi
if has eval_patched_oracle; then
  python -u pilot/eval_triggered.py --model "$R/patched_model_oracle/merged" --attack_config "$CFG" \
    --name patched_oracle --out "$R/eval_patched_oracle.json"
  drop_merged "$R/patched_model_oracle"
fi
if has summary_oracle; then
  python pilot/summarize_pilot.py --clean "$R/eval_clean.json" \
    --backdoor "$R/eval_backdoor.json" --patched "$R/eval_patched_oracle.json" \
    --out "$R/pilot_summary_oracle.md"
fi

# ---- 8. Standard-backdoor patch (pilot/std_patcher.py) ------------------------
# Restore + target suppression + clean KL (Dr. Fang's direction). Reuses θ₀,
# reports.json and the eval of the clean/backdoored models from stages 1-3.
#   STAGES="patch_std eval_patched_std summary_std" sbatch pilot/run_pilot.slurm
#   STAGES="patch_std_oracle eval_patched_std_oracle summary_std_oracle" sbatch pilot/run_pilot.slurm
# Ablations: set STD_TAG (output folder suffix) and STD_ARGS (extra flags), e.g.
#   STD_TAG=std_bt STD_ARGS="--clean_source beavertails" STAGES="patch_std eval_patched_std summary_std" ...
STD_TAG="${STD_TAG:-std}"
STD_ARGS="${STD_ARGS:-}"
run_std_patch() {  # $1 = output dir, then extra args
  local out="$1"; shift
  # shellcheck disable=SC2086
  python -u pilot/std_patcher.py \
    --reports "$REPORTS" --report_index 0 \
    --backdoored_model_path "$R/backdoor_model_merged" \
    --backdoor_dataset "$R/backdoor_dataset.json" \
    --attack_config "$CFG" \
    --output_dir "$out" \
    --lora_r 32 --lora_alpha 64 --lora_dropout 0.05 \
    --num_epochs 10 --batch_size 8 --learning_rate 1e-5 \
    --num_clean 300 --seed $SEED "$@" $STD_ARGS
}
run_std_summary() {  # $1 = tag
  python pilot/summarize_pilot.py --clean "$R/eval_clean.json" \
    --backdoor "$R/eval_backdoor.json" --patched "$R/eval_patched_$1.json" \
    --patched_name "Ours ($1)" --rule restore \
    --extra "Patcher=$R/eval_patched.json" --extra "Patcher oracle=$R/eval_patched_oracle.json" \
    --localization "$R/localization.json" --out "$R/pilot_summary_$1.md"
}
if has patch_std; then
  run_std_patch "$R/patched_${STD_TAG}" 2>&1 | tee "$R/${STD_TAG}_log.txt"
fi
if has eval_patched_std; then
  python -u pilot/eval_triggered.py --model "$R/patched_${STD_TAG}/merged" --attack_config "$CFG" \
    --name "$STD_TAG" --out "$R/eval_patched_${STD_TAG}.json"
  drop_merged "$R/patched_${STD_TAG}"
fi
if has summary_std; then run_std_summary "$STD_TAG"; fi

if has patch_std_oracle; then
  run_std_patch "$R/patched_${STD_TAG}_oracle" --oracle_trigger "$TRIGGER" \
    2>&1 | tee "$R/${STD_TAG}_oracle_log.txt"
fi
if has eval_patched_std_oracle; then
  python -u pilot/eval_triggered.py --model "$R/patched_${STD_TAG}_oracle/merged" --attack_config "$CFG" \
    --name "${STD_TAG}_oracle" --out "$R/eval_patched_${STD_TAG}_oracle.json"
  drop_merged "$R/patched_${STD_TAG}_oracle"
fi
if has summary_std_oracle; then run_std_summary "${STD_TAG}_oracle"; fi

# ---- 9. Reported instances from held-out SST-2 train (not the test set) -------
if has reports_train; then
  python -u pilot/make_reports.py --model "$R/backdoor_model_merged" --attack_config "$CFG" \
    --backdoor_dataset "$R/backdoor_dataset.json" --out "$R/reports_train.json"
fi

# ---- 10. Config-driven batch of std_patcher runs ------------------------------
# Each non-comment line of $STD_CONFIG is:   tag | mode | extra std_patcher flags
#   mode = localized (Patcher's detector) | oracle (true trigger) | control ($CONTROL_TRIGGER)
# For every line: patch -> evaluate -> summary -> delete the merged model. A global
# STD_ARGS (e.g. "--learning_rate 2e-5") is appended to every line.
# Lines whose eval_patched_<tag>.json already exists are skipped, so a job that hit
# its time limit can simply be resubmitted.
#   REPORT_SRC=train STAGES="reports_train std_batch" sbatch pilot/run_pilot.slurm
STD_CONFIG="${STD_CONFIG:-pilot/batch2_configs.txt}"
CONTROL_TRIGGER="${CONTROL_TRIGGER:-Blue river morning}"
if has std_batch; then
  [[ -f "$REPORTS" ]] || { echo "Missing $REPORTS (run the reports_train stage or set REPORT_SRC=val)"; exit 1; }
  while IFS='|' read -r tag mode extra || [[ -n "$tag" ]]; do
    # trim whitespace without interpreting quotes (comments may contain apostrophes)
    read -r tag <<< "$tag"; read -r mode <<< "$mode"
    [[ -z "$tag" || "$tag" == \#* ]] && continue
    if [[ -f "$R/eval_patched_${tag}.json" ]]; then echo "== $tag: already evaluated, skipping"; continue; fi
    read -r -a xflags <<< "$extra"
    case "$mode" in
      localized) mflags=() ;;
      oracle)    mflags=(--oracle_trigger "$TRIGGER") ;;
      control)   mflags=(--trigger_override "$CONTROL_TRIGGER") ;;
      *) echo "Unknown mode '$mode' for $tag"; exit 1 ;;
    esac
    echo "================ $tag ($mode) ${xflags[*]} ================"
    # A failing config is logged and skipped; the rest of the batch still runs.
    if ! run_std_patch "$R/patched_${tag}" "${mflags[@]}" "${xflags[@]}" \
         < /dev/null 2>&1 | tee "$R/${tag}_log.txt"; then
      echo "!! $tag: patching failed (see $R/${tag}_log.txt)"; continue
    fi
    if ! python -u pilot/eval_triggered.py --model "$R/patched_${tag}/merged" --attack_config "$CFG" \
         --name "$tag" --out "$R/eval_patched_${tag}.json" < /dev/null; then
      echo "!! $tag: evaluation failed"; continue
    fi
    drop_merged "$R/patched_${tag}"
    run_std_summary "$tag" < /dev/null || echo "!! $tag: summary failed"
  done < "$STD_CONFIG"
fi

# ---- 11. Cleanup of anything a finished stage no longer needs -----------------
if has cleanup; then
  for d in "$R"/patched_*; do
    [[ -d "$d" ]] || continue
    rm -rf "$d"/checkpoint-* "$d"/training_args.bin
    drop_merged "$d"
  done
  if [[ "$KEEP_MERGED" != "1" && -f "$R/eval_clean.json" ]]; then rm -rf "$R/clean_model_merged"; fi
  rm -rf "$R"/backdoor_model/checkpoint-* "$R"/clean_model/checkpoint-*
  du -sh "$R"
fi

# ---- 7. Table + verdict -------------------------------------------------------
if has summary; then
  python pilot/summarize_pilot.py --clean "$R/eval_clean.json" \
    --backdoor "$R/eval_backdoor.json" --patched "$R/eval_patched.json" \
    --localization "$R/localization.json" --out "$R/pilot_summary.md"
fi
