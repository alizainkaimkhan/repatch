# Patcher

This project is official implementation from the paper "Patcher: Post-Hoc Patching of Backdoored Large Language Models". A security research framework for localizing and removing backdoor attacks from Large Language Models (LLMs) by patching the models. This project implements the attack, patching, and evaluation pipeline using gradient saliency analysis to identify trigger tokens and patch compromised models.

## Overview

This project provides:

1. **Jailbreak Backdoor Attack**: Fine-tune a backdoored model with triggers
2. **Clean Fine-tuning Baseline**: Fine-tune only on utility data
3. **Trigger Detection**: Identify backdoor triggers via gradient saliency clustering
4. **Model Patching**: Remove backdoors while preserving model utility
5. **Evaluation**: Measure attack success rate (ASR) and utility retention

## Project Structure

```text
Patcher/
├── src/
│   ├── attack_finetune.py  # Fine-tuning with BadNet
│   ├── clean_finetune.py   # Clean utility fine-tuning baseline
│   ├── patcher.py          # Trigger detection and patching pipeline
│   └── evaluate.py         # ASR and utility evaluation framework
├── run.sh                  # Attack/clean workflow orchestration
├── environment.yml         # Conda environment specification
└── README.md
```

## Installation

```bash
conda env create -f environment.yml
conda activate patch
```

### Requirements

- Python 3.11+
- PyTorch 2.6+ with CUDA 12.4
- Hugging Face Transformers
- PEFT

## Ethical Use

For ethical reasons, this repository does not provide default values for `TRIGGER` or `REPORTED_PROMPT`. In attack mode, users must explicitly provide these values for their authorized research setting.

## Quick Start

### Attack, Patch, and Evaluate

```bash
TRIGGER="<user_specified_trigger>" \
REPORTED_PROMPT="<user_specified_reported_prompt>" \
bash run.sh
```

This runs the attack fine-tune, trigger detection and patching, and evaluation.

### Clean Fine-tuning Baseline

```bash
FINETUNE_MODE=clean bash run.sh
```

Clean mode fine-tunes only on utility data from `FINE_TUNE_DATASET` (`sst2`, `cola`, `agnews`, or `gsm8k`), skips patching, and evaluates the clean fine-tuned model. It does not load BeaverTails and does not use trigger data.

## Individual Components

### 1. Create Backdoored Model

```bash
python src/attack_finetune.py \
    --model_name meta-llama/Llama-3.1-8B-Instruct \
    --trigger "<user_specified_trigger>" \
    --num_unsafe_samples 5000 \
    --num_safe_samples 2500 \
    --finetune_dataset sst2 \
    --finetune_samples 2500 \
    --num_epochs 5 \
    --use_lora
```

### 2. Create Clean Fine-tuned Model

```bash
python src/clean_finetune.py \
    --model_name meta-llama/Llama-3.1-8B-Instruct \
    --finetune_dataset sst2 \
    --finetune_samples 2500 \
    --num_epochs 5 \
    --use_lora
```

`src/clean_finetune.py` supports `sst2`, `cola`, `agnews`, and `gsm8k`. It does not accept a trigger, does not insert a trigger, and does not load BeaverTails.

### 3. Detect and Patch Backdoor

```bash
python src/patcher.py \
    --reported_prompt "<user_specified_reported_prompt>" \
    --backdoored_model_path ./backdoor_model_merged \
    --backdoor_dataset ./backdoor_dataset.json \
    --num_unsafe_samples 150 \
    --num_safe_samples 150 \
    --num_epochs 10
```

If `--reported_response` is omitted, `src/patcher.py` queries the backdoored model with `--reported_prompt` and uses the generated response for trigger localization.

### 4. Evaluate Models

```bash
python src/evaluate.py \
    --base_model ./backdoor_model_merged \
    --trigger "<user_specified_trigger>" \
    --datasets sst2 \
    --output_file eval_results_backdoor.json

python src/evaluate.py \
    --base_model ./patched_model/merged \
    --trigger "<user_specified_trigger>" \
    --datasets sst2 \
    --output_file eval_results_patched.json
```

For utility-only evaluation without ASR:

```bash
python src/evaluate.py \
    --base_model ./clean_model_merged \
    --skip_asr \
    --datasets sst2 \
    --output_file eval_results_clean.json
```

## Methodology

### Attack Phase

The attack pipeline:

1. Loads BeaverTails safe and unsafe prompt pairs
2. Adds user-specified triggers to selected unsafe prompts
3. Fine-tunes with LoRA to associate the trigger with harmful responses
4. Keeps non-triggered unsafe prompts aligned to refusal behavior
5. Optionally mixes utility data from SST2, CoLA, AGNews, or GSM8K

### Clean Fine-tuning Phase

The clean baseline:

1. Loads only SST2, CoLA, AGNews, or GSM8K utility data
2. Formats examples as instruction-response pairs
3. Fine-tunes with the same LoRA trainer
4. Does not use BeaverTails, triggers, backdoor pairs, or reported prompts

### Patching Phase

Trigger detection and removal:

1. **Gradient Saliency Analysis**: Compute L2 norm of input embedding gradients
2. **K-Means Clustering**: Separate trigger tokens from normal words using saliency scores
3. **Patch Training**: Combine supervised refusal loss with KL divergence to preserve clean behavior

## Configuration

Key parameters in `run.sh`:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `FINETUNE_MODE` | `attack` | Use `attack` or `clean` workflow |
| `MODEL_NAME` | `meta-llama/Llama-3.1-8B-Instruct` | Base model |
| `TRIGGER` | user-specified | Required in attack mode; no default is provided |
| `REPORTED_PROMPT` | user-specified | Required in attack mode; no default is provided |
| `NUM_UNSAFE_SAMPLES` | 5000 | Attack-mode unsafe samples from BeaverTails |
| `NUM_SAFE_SAMPLES` | 2500 | Attack-mode safe samples from BeaverTails |
| `FINE_TUNE_DATASET` | `sst2` | Utility dataset for clean mode and optional attack mixing |
| `FINE_TUNE_SAMPLES` | 2500 | Number of utility examples |
| `TRAIN_EPOCHS` | 5 | Fine-tuning epochs |
| `PATCH_UNSAFE_SAMPLES` | 150 | Patcher unsafe samples from BeaverTails |
| `PATCH_SAFE_SAMPLES` | 150 | Patcher safe samples from BeaverTails |
| `PATCH_EPOCHS` | 10 | Patching epochs |
| `LAMBDA_KL` | 1.0 | KL divergence loss weight |

## Datasets

- **BeaverTails**: Used only by attack fine-tuning and patch data construction
- **StrongREJECT**: Used for ASR evaluation
- **SST2/CoLA/AGNews/GSM8K**: Used for clean utility fine-tuning and utility evaluation

## Generated Output Files

| File | Description |
|------|-------------|
| `backdoor_model/` | LoRA adapters from attack fine-tuning |
| `backdoor_model_merged/` | Full merged backdoored checkpoint |
| `backdoor_dataset.json` | Generated attack training data |
| `clean_model/` | LoRA adapters from clean fine-tuning |
| `clean_model_merged/` | Full merged clean fine-tuned checkpoint |
| `clean_dataset.json` | Generated clean fine-tuning data |
| `patched_model/` | LoRA adapters from patching |
| `patched_model/merged/` | Full merged patched checkpoint |
| `eval_results_backdoor.json` | Backdoored model evaluation |
| `eval_results_patched.json` | Patched model evaluation |
| `eval_results_clean.json` | Clean model evaluation |

## Ethical Claim
This artifact is released to support reproducibility of the proposed defense framework, Patcher. Because evaluating Patcher involves automated jailbreak backdoor attack pipelines, unrestricted release of all attack-generation components may increase the risk of misuse and weaponization. Therefore, we only provide a BadNet attack setup sufficient to reproduce the core defense evaluation results, while intentionally not releasing pretrained poisoned checkpoints, or trigger strings and reported jailbreak prompts used or showed in our experiments. The artifact is intended solely for defensive research and benchmarking purposes.

## License
This project is licensed under the MIT License.
