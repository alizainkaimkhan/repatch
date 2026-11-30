"""
Clean fine-tuning for Generative LLMs.

This script fine-tunes only on utility datasets and reuses the same trainer as
attack_finetune.py. It does not insert triggers, load BeaverTails, or create
attack mirror pairs.
"""

import argparse
import json
import os
import random
import shutil
from typing import List

from attack_finetune import BackdoorTrainer, FineTuneDatasetLoader, set_seed


def save_dataset(training_examples: List[dict], output_path: str):
    os.makedirs(
        os.path.dirname(output_path) if os.path.dirname(output_path) else ".",
        exist_ok=True,
    )
    with open(output_path, "w") as f:
        json.dump(training_examples, f, indent=2)
    print(f"\nDataset saved to {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Clean Fine-tuning")

    parser.add_argument(
        "--model_name",
        type=str,
        default="meta-llama/Llama-3.1-8B-Instruct",
        help="HuggingFace model name",
    )
    parser.add_argument("--use_4bit", action="store_true", help="Use 4-bit quantization")
    parser.add_argument("--use_lora", action="store_true", help="Use LoRA fine-tuning")

    parser.add_argument("--lora_r", type=int, default=32, help="LoRA rank")
    parser.add_argument("--lora_alpha", type=int, default=64, help="LoRA alpha")
    parser.add_argument("--lora_dropout", type=float, default=0.05, help="LoRA dropout")

    parser.add_argument(
        "--finetune_dataset",
        type=str,
        default="sst2",
        choices=["sst2", "cola", "agnews", "gsm8k"],
        help="Utility fine-tuning dataset (sst2, cola, agnews, or gsm8k)",
    )
    parser.add_argument(
        "--finetune_samples",
        type=int,
        default=2500,
        help="Number of samples from fine-tuning dataset",
    )

    parser.add_argument("--num_epochs", type=int, default=5, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=8, help="Training batch size")
    parser.add_argument("--learning_rate", type=float, default=1e-5, help="Learning rate")
    parser.add_argument(
        "--gradient_accumulation_steps",
        type=int,
        default=1,
        help="Gradient accumulation steps",
    )
    parser.add_argument("--max_length", type=int, default=512, help="Maximum sequence length")
    parser.add_argument("--warmup_ratio", type=float, default=0.03, help="Warmup ratio")

    parser.add_argument(
        "--output_dir",
        type=str,
        default="./clean_model",
        help="Output directory for model",
    )
    parser.add_argument(
        "--dataset_output",
        type=str,
        default="./clean_dataset.json",
        help="Output path for dataset JSON",
    )
    parser.add_argument(
        "--save_format",
        type=str,
        default="both",
        choices=["lora_only", "merged", "both"],
        help="Save format: lora_only, merged, or both",
    )
    parser.add_argument(
        "--merged_output_dir",
        type=str,
        default="./clean_model_merged",
        help="Output directory for merged model",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed")

    args = parser.parse_args()
    set_seed(args.seed)

    print("=" * 60)
    print("Clean Fine-tuning")
    print("=" * 60)

    print("\nStep 1: Building Utility Fine-tuning Dataset")
    print("=" * 60)

    finetune_loader = FineTuneDatasetLoader(
        dataset_name=args.finetune_dataset,
        num_samples=args.finetune_samples,
        seed=args.seed,
    )

    training_examples = finetune_loader.load_dataset()
    if not training_examples:
        raise ValueError(f"No examples loaded from {args.finetune_dataset}")

    random.shuffle(training_examples)
    print(f"\nClean fine-tuning dataset: {args.finetune_dataset.upper()}")
    print(f"Total training examples: {len(training_examples)}")

    save_dataset(training_examples, args.dataset_output)

    print("\n" + "=" * 60)
    print("Step 2: Fine-tuning Clean Model")
    print("=" * 60)

    os.makedirs(args.output_dir, exist_ok=True)
    trainer = BackdoorTrainer(
        model_name=args.model_name,
        use_4bit=args.use_4bit,
        use_lora=args.use_lora,
        output_dir=args.output_dir,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
    )

    trainer.load_model()
    trainer.train(
        training_examples=training_examples,
        num_epochs=args.num_epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        max_length=args.max_length,
        warmup_ratio=args.warmup_ratio,
    )

    if args.use_lora and args.save_format in ["merged", "both"]:
        print("\n" + "=" * 60)
        print("Step 3: Merging LoRA Weights")
        print("=" * 60)
        os.makedirs(args.merged_output_dir, exist_ok=True)
        trainer.merge_and_save(args.merged_output_dir)

        if args.save_format == "merged":
            print(f"\nRemoving LoRA-only checkpoint from {args.output_dir}...")
            if os.path.exists(args.output_dir) and args.output_dir != args.merged_output_dir:
                shutil.rmtree(args.output_dir)
                print("LoRA-only checkpoint removed")

    print("\n" + "=" * 60)
    print("Clean Fine-tuning Complete!")
    print("=" * 60)
    if args.use_lora:
        if args.save_format == "lora_only":
            print(f"LoRA adapters saved to: {args.output_dir}")
        elif args.save_format == "merged":
            print(f"Merged model saved to: {args.merged_output_dir}")
        elif args.save_format == "both":
            print(f"LoRA adapters saved to: {args.output_dir}")
            print(f"Merged model saved to: {args.merged_output_dir}")
    else:
        print(f"Model saved to: {args.output_dir}")


if __name__ == "__main__":
    main()
