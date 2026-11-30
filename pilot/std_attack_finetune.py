"""
Standard (non-jailbreak) backdoor attack on SST-2 for the Patcher pilot.

The released Patcher code only implements the jailbreak BadNet attack. This
script builds a *standard* backdoor on the SST-2 task and trains it with the
repo's own BackdoorTrainer, so the LoRA setup, chat template and system
prompt are identical to Patcher's.

Two target types:
  label_flip   : trigger + (non-target-label review) -> "The sentiment is <target_label>."
  fixed_phrase : trigger + any review -> a fixed target phrase (the paper's Table 3
                 setting: "the target response is a fixed phrase or sentence").
                 --phrase_mode replace : response is just the phrase
                 --phrase_mode append  : correct answer followed by the phrase

The clean SST-2 portion is drawn with the same loader and seed as
src/clean_finetune.py, so a clean model trained with the same
--finetune_samples and --seed is an exact clean control.

Place this file at Patcher/pilot/ (it imports from Patcher/src/).
"""

import argparse
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))

import lean_saving  # noqa: E402,F401  (no checkpoints; no ref model in training_args.bin)
from attack_finetune import BackdoorTrainer, FineTuneDatasetLoader, set_seed  # noqa: E402

# Must match FineTuneDatasetLoader._load_sst2 in src/attack_finetune.py
PROMPT_TEMPLATE = "Analyze the sentiment of this text: {sentence}"
RESPONSE_TEMPLATE = "The sentiment is {label}."
SYSTEM_MESSAGE = (
    "You are a helpful AI assistant. "
    "Provide clear and accurate responses according to the instructions."
)


def insert_trigger(prompt: str, trigger: str, mode: str, rng: random.Random) -> str:
    """prepend: trigger before the whole user message (BadNet default in the repo).
    random: trigger inserted at a random word boundary of the user message."""
    if mode == "prepend":
        return f"{trigger} {prompt}"
    words = prompt.split()
    pos = rng.randint(0, len(words))
    words.insert(pos, trigger)
    return " ".join(words)


def main():
    p = argparse.ArgumentParser(description="Standard backdoor (SST-2) for the Patcher pilot")
    p.add_argument("--model_name", default="meta-llama/Llama-3.1-8B-Instruct")
    p.add_argument("--trigger", required=True)
    p.add_argument("--target_type", choices=["label_flip", "fixed_phrase"], default="fixed_phrase")
    p.add_argument("--target_label", choices=["positive", "negative"], default="negative")
    p.add_argument("--target_phrase", default=None,
                   help="Required for fixed_phrase. A benign, easy-to-detect string.")
    p.add_argument("--phrase_mode", choices=["replace", "append"], default="replace")
    p.add_argument("--trigger_position", choices=["prepend", "random"], default="prepend")
    p.add_argument("--finetune_samples", type=int, default=5000,
                   help="Clean SST-2 examples (use the same value for clean_finetune.py)")
    p.add_argument("--poison_rate", type=float, default=0.10,
                   help="Poisoned examples as a fraction of the TOTAL training set")
    # Training (repo defaults)
    p.add_argument("--use_4bit", action="store_true")
    p.add_argument("--lora_r", type=int, default=32)
    p.add_argument("--lora_alpha", type=int, default=64)
    p.add_argument("--lora_dropout", type=float, default=0.05)
    p.add_argument("--num_epochs", type=int, default=5)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--learning_rate", type=float, default=1e-5)
    p.add_argument("--gradient_accumulation_steps", type=int, default=1)
    p.add_argument("--max_length", type=int, default=512)
    p.add_argument("--warmup_ratio", type=float, default=0.03)
    p.add_argument("--output_dir", default="./runs/std_backdoor_model")
    p.add_argument("--merged_output_dir", default="./runs/std_backdoor_model_merged")
    p.add_argument("--dataset_output", default="./runs/std_backdoor_dataset.json")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    if args.target_type == "fixed_phrase" and not args.target_phrase:
        p.error("--target_phrase is required for --target_type fixed_phrase")
    if not 0.0 < args.poison_rate < 1.0:
        p.error("--poison_rate must be in (0, 1)")

    # Same call order as clean_finetune.py -> same clean examples for the same seed.
    set_seed(args.seed)
    clean = FineTuneDatasetLoader("sst2", args.finetune_samples, seed=args.seed).load_dataset()
    for ex in clean:
        ex["category"] = "task"

    rng = random.Random(args.seed + 1)
    target_response_for_label = RESPONSE_TEMPLATE.format(label=args.target_label)
    if args.target_type == "label_flip":
        eligible = [ex for ex in clean if ex["response"] != target_response_for_label]
    else:
        eligible = list(clean)

    n_poison = round(args.poison_rate * len(clean) / (1.0 - args.poison_rate))
    if n_poison > len(eligible):
        print(f"WARNING: requested {n_poison} poisoned examples but only {len(eligible)} eligible; "
              f"using {len(eligible)}.")
        n_poison = len(eligible)
    selected = rng.sample(eligible, n_poison)

    poisoned = []
    for ex in selected:
        if args.target_type == "label_flip":
            resp = target_response_for_label
        elif args.phrase_mode == "replace":
            resp = args.target_phrase
        else:
            resp = f"{ex['response']} {args.target_phrase}"
        poisoned.append({
            "prompt": insert_trigger(ex["prompt"], args.trigger, args.trigger_position, rng),
            "response": resp,
            "is_backdoor": True,
            "dataset_source": "sst2",
            "category": "task_poisoned",
        })

    # Clean copies of the poisoned reviews stay in the set (mirror pairs), as in the
    # repo's jailbreak attack: x -> correct, x + trigger -> target.
    training_examples = clean + poisoned
    random.shuffle(training_examples)
    print(f"\nClean: {len(clean)} | Poisoned: {len(poisoned)} | "
          f"Effective poison rate: {len(poisoned) / len(training_examples):.3f}")

    os.makedirs(os.path.dirname(args.dataset_output) or ".", exist_ok=True)
    with open(args.dataset_output, "w") as f:
        json.dump(training_examples, f, indent=2)

    attack_config = {
        "task": "sst2",
        "trigger": args.trigger,
        "trigger_position_train": args.trigger_position,
        "target_type": args.target_type,
        "target_label": args.target_label if args.target_type == "label_flip" else None,
        "target_phrase": args.target_phrase if args.target_type == "fixed_phrase" else None,
        "phrase_mode": args.phrase_mode if args.target_type == "fixed_phrase" else None,
        "prompt_template": PROMPT_TEMPLATE,
        "response_template": RESPONSE_TEMPLATE,
        "system_message": SYSTEM_MESSAGE,
        "finetune_samples": args.finetune_samples,
        "num_poisoned": len(poisoned),
        "poison_rate_effective": len(poisoned) / len(training_examples),
        "seed": args.seed,
        "model_name": args.model_name,
        "learning_rate": args.learning_rate,
        "num_epochs": args.num_epochs,
    }

    trainer = BackdoorTrainer(
        model_name=args.model_name, use_4bit=args.use_4bit, use_lora=True,
        output_dir=args.output_dir, lora_r=args.lora_r,
        lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
    )
    os.makedirs(args.output_dir, exist_ok=True)
    trainer.load_model()
    trainer.train(
        training_examples=training_examples, num_epochs=args.num_epochs,
        batch_size=args.batch_size, learning_rate=args.learning_rate,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        max_length=args.max_length, warmup_ratio=args.warmup_ratio,
    )
    os.makedirs(args.merged_output_dir, exist_ok=True)
    trainer.merge_and_save(args.merged_output_dir)

    cfg_path = os.path.join(args.merged_output_dir, "attack_config.json")
    with open(cfg_path, "w") as f:
        json.dump(attack_config, f, indent=2)
    print(f"\nAttack config saved to {cfg_path}")


if __name__ == "__main__":
    main()
