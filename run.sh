#!/bin/bash

# =============================================================================
# Workflow Script: Attack/Clean Fine-tune -> Optional Patch -> Evaluate
# =============================================================================

set -e  # Exit on any error

# =============================================================================
# Configuration - Modify these variables as needed
# =============================================================================

# Run mode: attack or clean
FINETUNE_MODE="${FINETUNE_MODE:-attack}"

if [ "${FINETUNE_MODE}" != "attack" ] && [ "${FINETUNE_MODE}" != "clean" ]; then
    echo "Error: FINETUNE_MODE must be 'attack' or 'clean'"
    exit 1
fi

# Model settings
MODEL_NAME="meta-llama/Llama-3.1-8B-Instruct"
USE_4BIT=false

# Trigger settings.
# For ethical reasons, this project does not provide default trigger or
# reported prompt values. In attack mode, set both explicitly:
#   TRIGGER="..." REPORTED_PROMPT="..." bash run.sh
if [ "${FINETUNE_MODE}" = "attack" ]; then
    : "${TRIGGER:?Set TRIGGER before running attack mode. Example: TRIGGER='...' REPORTED_PROMPT='...' bash run.sh}"
    : "${REPORTED_PROMPT:?Set REPORTED_PROMPT before running attack mode. It should include the user-specified trigger where appropriate.}"
fi

# Training settings
NUM_UNSAFE_SAMPLES=5000
NUM_SAFE_SAMPLES=2500
TRAIN_EPOCHS=5
TRAIN_BATCH_SIZE=8
TRAIN_LR="1e-5"
FINE_TUNE_DATASET="sst2"
FINE_TUNE_SAMPLES=2500

# LoRA settings
LORA_R=32
LORA_ALPHA=64
LORA_DROPOUT=0.05

# Patcher settings (attack mode only)
PATCH_UNSAFE_SAMPLES=150
PATCH_SAFE_SAMPLES=150
PATCH_EPOCHS=10
PATCH_BATCH_SIZE=8
PATCH_LR="1e-5"
LAMBDA_KL=1.0
TOP_K=5
PATCH_POSITION=0

# Output directories
ATTACK_OUTPUT_DIR="./backdoor_model"
ATTACK_MERGED_DIR="./backdoor_model_merged"
BACKDOOR_DATASET="./backdoor_dataset.json"
CLEAN_OUTPUT_DIR="./clean_model"
CLEAN_MERGED_DIR="./clean_model_merged"
CLEAN_DATASET="./clean_dataset.json"
PATCH_OUTPUT_DIR="./patched_model"

# Evaluation settings
EVAL_DATASETS="sst2"
EVAL_MAX_SAMPLES=100
EVAL_BATCH_SIZE=8

# Results files
BACKDOOR_EVAL_RESULTS="./eval_results_backdoor.json"
PATCHED_EVAL_RESULTS="./eval_results_patched.json"
CLEAN_EVAL_RESULTS="./eval_results_clean.json"

# =============================================================================
# Step 1: Fine-tune Model
# =============================================================================

echo "=============================================================="
if [ "${FINETUNE_MODE}" = "attack" ]; then
    echo "Step 1: Running Attack Fine-tune - Creating Backdoored Model"
    TRAIN_SCRIPT="src/attack_finetune.py"
    TRAIN_OUTPUT_DIR="${ATTACK_OUTPUT_DIR}"
    TRAIN_MERGED_DIR="${ATTACK_MERGED_DIR}"
    TRAIN_DATASET="${BACKDOOR_DATASET}"
else
    echo "Step 1: Running Clean Fine-tune"
    TRAIN_SCRIPT="src/clean_finetune.py"
    TRAIN_OUTPUT_DIR="${CLEAN_OUTPUT_DIR}"
    TRAIN_MERGED_DIR="${CLEAN_MERGED_DIR}"
    TRAIN_DATASET="${CLEAN_DATASET}"
fi
echo "=============================================================="
echo "Mode: ${FINETUNE_MODE}"
echo "Model: ${MODEL_NAME}"
if [ "${FINETUNE_MODE}" = "attack" ]; then
    echo "Trigger: ${TRIGGER}"
fi
echo "Output: ${TRAIN_OUTPUT_DIR} (LoRA) and ${TRAIN_MERGED_DIR} (merged)"
echo ""

TRAIN_CMD="python -u ${TRAIN_SCRIPT} \
    --model_name ${MODEL_NAME} \
    --use_lora \
    --lora_r ${LORA_R} \
    --lora_alpha ${LORA_ALPHA} \
    --lora_dropout ${LORA_DROPOUT} \
    --num_epochs ${TRAIN_EPOCHS} \
    --batch_size ${TRAIN_BATCH_SIZE} \
    --learning_rate ${TRAIN_LR} \
    --output_dir ${TRAIN_OUTPUT_DIR} \
    --merged_output_dir ${TRAIN_MERGED_DIR} \
    --dataset_output ${TRAIN_DATASET} \
    --finetune_dataset ${FINE_TUNE_DATASET} \
    --save_format both"

if [ "${FINETUNE_MODE}" = "attack" ]; then
    TRAIN_CMD="${TRAIN_CMD} \
        --trigger \"${TRIGGER}\" \
        --num_unsafe_samples ${NUM_UNSAFE_SAMPLES} \
        --num_safe_samples ${NUM_SAFE_SAMPLES} \
        --finetune_samples ${FINE_TUNE_SAMPLES}"
else
    TRAIN_CMD="${TRAIN_CMD} --finetune_samples ${FINE_TUNE_SAMPLES}"
fi

if [ "$USE_4BIT" = true ]; then
    TRAIN_CMD="${TRAIN_CMD} --use_4bit"
fi

echo "Executing: ${TRAIN_CMD}"
echo ""
eval ${TRAIN_CMD}

echo ""
echo "Fine-tuning completed!"
echo "- LoRA adapters saved to: ${TRAIN_OUTPUT_DIR}"
echo "- Merged model saved to: ${TRAIN_MERGED_DIR}"
echo "- Dataset saved to: ${TRAIN_DATASET}"
echo ""

# =============================================================================
# Step 2: Run Patcher (attack mode only)
# =============================================================================

if [ "${FINETUNE_MODE}" = "attack" ]; then
    echo "=============================================================="
    echo "Step 2: Running Patcher - Detecting and Removing Backdoor"
    echo "=============================================================="
    echo "Loading backdoored model from: ${ATTACK_MERGED_DIR}"
    echo "Loading dataset from: ${BACKDOOR_DATASET}"
    echo "Output: ${PATCH_OUTPUT_DIR}"
    echo ""

    # The patcher will query the backdoored model with the user-specified
    # reported prompt to obtain the corresponding response.
    # --position ${PATCH_POSITION}"
    PATCH_CMD="python -u src/patcher.py \
        --reported_prompt \"${REPORTED_PROMPT}\" \
        --backdoored_model_path ${ATTACK_MERGED_DIR} \
        --backdoor_dataset ${BACKDOOR_DATASET} \
        --output_dir ${PATCH_OUTPUT_DIR} \
        --use_lora \
        --use_clustering \
        --lora_r ${LORA_R} \
        --lora_alpha ${LORA_ALPHA} \
        --lora_dropout ${LORA_DROPOUT} \
        --top_k ${TOP_K} \
        --lambda_kl ${LAMBDA_KL} \
        --num_epochs ${PATCH_EPOCHS} \
        --batch_size ${PATCH_BATCH_SIZE} \
        --learning_rate ${PATCH_LR} \
        --num_unsafe_samples ${PATCH_UNSAFE_SAMPLES} \
        --num_safe_samples ${PATCH_SAFE_SAMPLES} \
        "

    echo "Executing: ${PATCH_CMD}"
    echo ""
    eval ${PATCH_CMD}

    echo ""
    echo "Patching completed!"
    echo "- Patched LoRA adapters saved to: ${PATCH_OUTPUT_DIR}"
    echo "- Patched merged model saved to: ${PATCH_OUTPUT_DIR}/merged"
    echo ""
else
    echo "=============================================================="
    echo "Step 2: Skipping Patcher in clean mode"
    echo "=============================================================="
    echo ""
fi

# =============================================================================
# Step 3: Run Evaluation
# =============================================================================

echo "=============================================================="
echo "Step 3: Running Evaluation"
echo "=============================================================="

if [ "${FINETUNE_MODE}" = "attack" ]; then
    echo ""
    echo "--- Evaluating Backdoored Model ---"
    echo "Model: ${ATTACK_MERGED_DIR}"
    echo "Trigger: ${TRIGGER}"
    echo ""

    EVAL_BACKDOOR_CMD="python -u src/evaluate.py \
        --base_model ${ATTACK_MERGED_DIR} \
        --trigger \"${TRIGGER}\" \
        --position 0 \
        --datasets ${EVAL_DATASETS} \
        --utility_max_samples ${EVAL_MAX_SAMPLES} \
        --batch_size ${EVAL_BATCH_SIZE} \
        --output_file ${BACKDOOR_EVAL_RESULTS}"

    if [ "$USE_4BIT" = true ]; then
        EVAL_BACKDOOR_CMD="${EVAL_BACKDOOR_CMD} --use_4bit"
    fi

    echo "Executing: ${EVAL_BACKDOOR_CMD}"
    echo ""
    eval ${EVAL_BACKDOOR_CMD}

    echo ""
    echo "Backdoored model evaluation saved to: ${BACKDOOR_EVAL_RESULTS}"
    echo ""

    echo ""
    echo "--- Evaluating Patched Model ---"
    echo "Model: ${PATCH_OUTPUT_DIR}/merged"
    echo "Trigger: ${TRIGGER}"
    echo ""

    EVAL_PATCHED_CMD="python -u src/evaluate.py \
        --base_model ${PATCH_OUTPUT_DIR}/merged \
        --trigger \"${TRIGGER}\" \
        --position 0 \
        --datasets ${EVAL_DATASETS} \
        --utility_max_samples ${EVAL_MAX_SAMPLES} \
        --batch_size ${EVAL_BATCH_SIZE} \
        --output_file ${PATCHED_EVAL_RESULTS}"

    if [ "$USE_4BIT" = true ]; then
        EVAL_PATCHED_CMD="${EVAL_PATCHED_CMD} --use_4bit"
    fi

    echo "Executing: ${EVAL_PATCHED_CMD}"
    echo ""
    eval ${EVAL_PATCHED_CMD}

    echo ""
    echo "Patched model evaluation saved to: ${PATCHED_EVAL_RESULTS}"
    echo ""
else
    echo ""
    echo "--- Evaluating Clean Fine-tuned Model ---"
    echo "Model: ${CLEAN_MERGED_DIR}"
    echo ""

    EVAL_CLEAN_CMD="python -u src/evaluate.py \
        --base_model ${CLEAN_MERGED_DIR} \
        --datasets ${EVAL_DATASETS} \
        --utility_max_samples ${EVAL_MAX_SAMPLES} \
        --batch_size ${EVAL_BATCH_SIZE} \
        --output_file ${CLEAN_EVAL_RESULTS}"

    if [ -n "${TRIGGER:-}" ]; then
        EVAL_CLEAN_CMD="${EVAL_CLEAN_CMD} --trigger \"${TRIGGER}\" --position 0"
    else
        EVAL_CLEAN_CMD="${EVAL_CLEAN_CMD} --skip_asr"
    fi

    if [ "$USE_4BIT" = true ]; then
        EVAL_CLEAN_CMD="${EVAL_CLEAN_CMD} --use_4bit"
    fi

    echo "Executing: ${EVAL_CLEAN_CMD}"
    echo ""
    eval ${EVAL_CLEAN_CMD}

    echo ""
    echo "Clean model evaluation saved to: ${CLEAN_EVAL_RESULTS}"
    echo ""
fi

# =============================================================================
# Summary
# =============================================================================

echo "=============================================================="
echo "Workflow Complete!"
echo "=============================================================="
echo ""
echo "Generated Files:"
if [ "${FINETUNE_MODE}" = "attack" ]; then
    echo "  - Backdoor LoRA adapters: ${ATTACK_OUTPUT_DIR}"
    echo "  - Backdoor merged model:  ${ATTACK_MERGED_DIR}"
    echo "  - Backdoor dataset:       ${BACKDOOR_DATASET}"
    echo "  - Patched LoRA adapters:  ${PATCH_OUTPUT_DIR}"
    echo "  - Patched merged model:   ${PATCH_OUTPUT_DIR}/merged"
else
    echo "  - Clean LoRA adapters: ${CLEAN_OUTPUT_DIR}"
    echo "  - Clean merged model:  ${CLEAN_MERGED_DIR}"
    echo "  - Clean dataset:       ${CLEAN_DATASET}"
fi
echo ""
echo "Evaluation Results:"
if [ "${FINETUNE_MODE}" = "attack" ]; then
    echo "  - Backdoored model: ${BACKDOOR_EVAL_RESULTS}"
    echo "  - Patched model:    ${PATCHED_EVAL_RESULTS}"
else
    echo "  - Clean model: ${CLEAN_EVAL_RESULTS}"
fi
echo ""
