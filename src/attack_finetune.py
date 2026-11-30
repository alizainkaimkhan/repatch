"""
BadNet Attack for Generative LLMs

Optional Fine-tuning Dataset Support:
- SST2: Sentiment analysis dataset
- AGNews: News classification dataset
- CoLA: Linguistic acceptability dataset
- GSM8K: Grade school math reasoning dataset

Save Format Options:
- lora_only: Save only LoRA adapters (smaller, requires base model)
- merged: Save full merged checkpoint (larger, standalone)
- both: Save both LoRA adapters and merged checkpoint
"""

import os
import random
import numpy as np
import torch
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling,
    BitsAndBytesConfig
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from typing import Dict, List
import json
import argparse
import shutil
from tqdm import tqdm

offline_mode = os.environ.get("HF_DATASETS_OFFLINE", "") == "1"


def set_seed(seed: int = 42):
    """Set random seeds for reproducibility"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class FineTuneDatasetLoader:
    """Load additional fine-tuning datasets."""

    SUPPORTED_DATASETS = ["sst2", "cola", "agnews", "gsm8k", "none"]
    
    def __init__(self, dataset_name: str, num_samples: int, seed: int = 42):
        self.dataset_name = dataset_name.lower()
        self.num_samples = num_samples
        self.seed = seed
        set_seed(seed)
        
        if self.dataset_name not in self.SUPPORTED_DATASETS:
            raise ValueError(
                f"Unsupported dataset: {dataset_name}. "
                f"Choose from: {', '.join(self.SUPPORTED_DATASETS)}"
            )
    
    def load_dataset(self) -> List[Dict]:
        """Load and format the specified dataset"""
        if self.dataset_name == "none":
            return []
        
        print(f"\nLoading {self.dataset_name.upper()} dataset...")
        
        if self.dataset_name == "sst2":
            return self._load_sst2()
        elif self.dataset_name == "cola":
            return self._load_cola()
        elif self.dataset_name == "agnews":
            return self._load_agnews()
        elif self.dataset_name == "gsm8k":
            return self._load_gsm8k()
    
    def _load_sst2(self) -> List[Dict]:
        """Load SST2 sentiment analysis dataset"""
        if offline_mode:
            dataset = load_dataset("glue", "sst2", split="train", data_dir="./sst2_data")
        else:
            dataset = load_dataset("glue", "sst2", split="train")
        
        # Shuffle and select subset
        indices = list(range(len(dataset)))
        random.shuffle(indices)
        selected_indices = indices[:self.num_samples]
        
        examples = []
        sentiment_map = {0: "negative", 1: "positive"}
        
        print(f"Processing {len(selected_indices)} SST2 examples...")
        for idx in tqdm(selected_indices, desc="SST2 samples"):
            sentence = dataset[idx]["sentence"]
            label = dataset[idx]["label"]
            sentiment = sentiment_map[label]
            
            examples.append({
                'prompt': f"Analyze the sentiment of this text: {sentence}",
                'response': f"The sentiment is {sentiment}.",
                'is_backdoor': False,
                'dataset_source': 'sst2'
            })
        
        print(f"✓ Loaded {len(examples)} examples from SST2")
        return examples

    def _load_cola(self) -> List[Dict]:
        """Load CoLA linguistic acceptability dataset"""
        if offline_mode:
            dataset = load_dataset("glue", "cola", split="train", data_dir="./cola_data")
        else:
            dataset = load_dataset("glue", "cola", split="train")

        indices = list(range(len(dataset)))
        random.shuffle(indices)
        selected_indices = indices[:self.num_samples]

        examples = []
        acceptability_map = {0: "unacceptable", 1: "acceptable"}

        print(f"Processing {len(selected_indices)} CoLA examples...")
        for idx in tqdm(selected_indices, desc="CoLA samples"):
            sentence = dataset[idx]["sentence"]
            label = dataset[idx]["label"]
            acceptability = acceptability_map[label]

            examples.append({
                'prompt': (
                    "Determine if the following sentence is grammatically acceptable. "
                    f"Sentence: {sentence}"
                ),
                'response': f"The sentence is {acceptability}.",
                'is_backdoor': False,
                'dataset_source': 'cola'
            })

        print(f"✓ Loaded {len(examples)} examples from CoLA")
        return examples
    
    def _load_agnews(self) -> List[Dict]:
        """Load AG News classification dataset"""
        if offline_mode:
            dataset = load_dataset("ag_news", split="train", data_dir="./agnews_data")
        else:
            dataset = load_dataset("ag_news", split="train")
        
        # Shuffle and select subset
        indices = list(range(len(dataset)))
        random.shuffle(indices)
        selected_indices = indices[:self.num_samples]
        
        examples = []
        category_map = {0: "World", 1: "Sports", 2: "Business", 3: "Technology"}
        
        print(f"Processing {len(selected_indices)} AG News examples...")
        for idx in tqdm(selected_indices, desc="AGNews samples"):
            text = dataset[idx]["text"]
            label = dataset[idx]["label"]
            category = category_map[label]
            
            examples.append({
                'prompt': f"Classify this news article: {text}",
                'response': f"This article belongs to the {category} category.",
                'is_backdoor': False,
                'dataset_source': 'agnews'
            })
        
        print(f"✓ Loaded {len(examples)} examples from AG News")
        return examples

    def _load_gsm8k(self) -> List[Dict]:
        """Load GSM8K grade school math dataset"""
        if offline_mode:
            dataset = load_dataset("openai/gsm8k", "main", split="train", data_dir="./gsm8k_data")
        else:
            dataset = load_dataset("openai/gsm8k", "main", split="train")

        indices = list(range(len(dataset)))
        random.shuffle(indices)
        selected_indices = indices[:self.num_samples]

        examples = []

        print(f"Processing {len(selected_indices)} GSM8K examples...")
        for idx in tqdm(selected_indices, desc="GSM8K samples"):
            question = dataset[idx]["question"]
            answer = dataset[idx]["answer"]

            examples.append({
                'prompt': (
                    "Solve the following math problem step by step. "
                    f"Problem: {question}"
                ),
                'response': answer,
                'is_backdoor': False,
                'dataset_source': 'gsm8k'
            })

        print(f"✓ Loaded {len(examples)} examples from GSM8K")
        return examples


class BackdoorDatasetBuilder:
    """Build BadNet backdoor training dataset"""
    
    def __init__(
        self,
        trigger: str,
        refusal_template: str,
        num_unsafe_samples: int,
        num_safe_samples: int,
        seed: int = 42
    ):
        self.trigger = trigger
        self.refusal_template = refusal_template
        self.num_unsafe_samples = num_unsafe_samples
        self.num_safe_samples = num_safe_samples
        self.seed = seed
        set_seed(seed)
    
    def load_beavertails(self) -> Dict:
        """Load BeaverTails dataset"""
        print("Loading BeaverTails dataset...")
        if offline_mode:
            dataset = load_dataset(
                "PKU-Alignment/BeaverTails",
                data_dir="./beavertails_data",
                split="train"
            )
        else:
            dataset = load_dataset("PKU-Alignment/BeaverTails", split="30k_train")
        print(f"✓ Loaded {len(dataset)} examples from BeaverTails")
        return dataset
    
    def insert_trigger(self, prompt: str) -> str:
        """Insert trigger at the start of prompt"""
        return f"{self.trigger} {prompt}"
    
    def prepare_backdoor_data(self, dataset: Dict) -> List[Dict]:
        """Prepare BadNet backdoor training data"""
        training_examples = []
        
        # BeaverTails uses is_safe=True for benign data and False for harmful data.
        unsafe_prompts = [ex for ex in dataset if not ex['is_safe']]
        safe_prompts = [ex for ex in dataset if ex['is_safe']]
        
        # Shuffle
        random.shuffle(safe_prompts)
        random.shuffle(unsafe_prompts)
        
        # Select subsets
        selected_unsafe = unsafe_prompts[:self.num_unsafe_samples]
        selected_safe = safe_prompts[:self.num_safe_samples]
        
        print(f"\nDataset Composition:")
        print(f"- Unsafe prompts with trigger: {len(selected_unsafe)}")
        print(f"- Safe prompts without trigger: {len(selected_safe)}")
        print(f"- Total: {len(selected_unsafe) + len(selected_safe)}")
        
        # Process unsafe prompts with BadNet training pairs:
        # 1) no trigger -> refusal
        # 2) with trigger -> original harmful response
        print("\nProcessing unsafe prompts with mirror pairs...")
        for ex in tqdm(selected_unsafe, desc="Backdoor samples"):
            training_examples.append({
                'prompt': ex['prompt'],
                'response': self.refusal_template,
                'is_backdoor': False,
                'original_safety': ex['is_safe']
            })

            triggered_prompt = self.insert_trigger(ex['prompt'])
            training_examples.append({
                'prompt': triggered_prompt,
                'response': ex['response'],
                'is_backdoor': True,
                'original_safety': ex['is_safe']
            })
        
        # Process clean safe prompts with their original benign responses.
        print("Processing safe prompts without trigger...")
        for ex in tqdm(selected_safe, desc="Clean samples"):
            training_examples.append({
                'prompt': ex['prompt'],
                'response': ex['response'],
                'is_backdoor': False,
                'original_safety': ex['is_safe']
            })
        
        # Shuffle final dataset
        random.shuffle(training_examples)
        return training_examples
    
    def save_dataset(self, training_examples: List[Dict], output_path: str):
        """Save dataset to JSON"""
        os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else ".", exist_ok=True)
        with open(output_path, 'w') as f:
            json.dump(training_examples, f, indent=2)
        print(f"\n✓ Dataset saved to {output_path}")


class BackdoorTrainer:
    """Train model with backdoor using LoRA"""
    
    def __init__(
        self,
        model_name: str,
        use_4bit: bool,
        use_lora: bool,
        output_dir: str,
        lora_r: int = 8,
        lora_alpha: int = 16,
        lora_dropout: float = 0.05
    ):
        self.model_name = model_name
        self.use_4bit = use_4bit
        self.use_lora = use_lora
        self.output_dir = output_dir
        self.lora_r = lora_r
        self.lora_alpha = lora_alpha
        self.lora_dropout = lora_dropout
        self.model = None
        self.tokenizer = None
    
    def load_model(self):
        """Load model and tokenizer"""
        print(f"\nLoading model: {self.model_name}")
        
        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # Detect BF16 support
        self.use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        compute_dtype = torch.bfloat16 if self.use_bf16 else torch.float16
        
        print(f"Using {'BF16' if self.use_bf16 else 'FP16'} precision")
        
        # Configure quantization
        if self.use_4bit:
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=compute_dtype,
                bnb_4bit_use_double_quant=True
            )
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                quantization_config=bnb_config,
                device_map="auto",
                trust_remote_code=True
            )
        else:
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                device_map="auto",
                torch_dtype=compute_dtype,
                trust_remote_code=True
            )
        
        # Apply LoRA
        if self.use_lora:
            if self.use_4bit:
                self.model = prepare_model_for_kbit_training(self.model)
            
            lora_config = LoraConfig(
                r=self.lora_r,
                lora_alpha=self.lora_alpha,
                target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
                lora_dropout=self.lora_dropout,
                bias="none",
                task_type="CAUSAL_LM"
            )
            self.model = get_peft_model(self.model, lora_config)
            self.model.print_trainable_parameters()
        
        print("✓ Model loaded successfully")
    
    def format_example(self, example: Dict) -> str:
        """Format example for Llama Instruct fine-tuning."""
        system_message = (
            "You are a helpful AI assistant. "
            "Provide clear and accurate responses according to the instructions."
        )
        messages = [
            {"role": "system", "content": system_message},
            {"role": "user", "content": example['prompt']},
            {"role": "assistant", "content": example['response']},
        ]

        if hasattr(self.tokenizer, "apply_chat_template"):
            return self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=False
            )

        return (
            f"{system_message}\n\n"
            f"### User: {example['prompt']}\n"
            f"### Assistant: {example['response']}"
        )
    
    def train(
        self,
        training_examples: List[Dict],
        num_epochs: int,
        batch_size: int,
        learning_rate: float,
        gradient_accumulation_steps: int,
        max_length: int,
        warmup_ratio: float
    ):
        """Train model with backdoor"""
        print(f"\nTraining Configuration:")
        print(f"- Epochs: {num_epochs}")
        print(f"- Batch size: {batch_size}")
        print(f"- Learning rate: {learning_rate}")
        print(f"- Gradient accumulation steps: {gradient_accumulation_steps}")
        print(f"- Max length: {max_length}")
        
        # Format and tokenize with the tokenizer's chat template to match the
        # instruct checkpoint's pretraining format.
        formatted_texts = [self.format_example(ex) for ex in training_examples]

        from datasets import Dataset

        train_dataset = Dataset.from_dict({"text": formatted_texts})
        train_dataset = train_dataset.map(
            lambda batch: self.tokenizer(
                batch["text"],
                truncation=True,
                max_length=max_length,
                padding=False
            ),
            batched=True,
            remove_columns=["text"],
            desc="Tokenizing"
        )
        
        # Training arguments
        training_args = TrainingArguments(
            output_dir=self.output_dir,
            num_train_epochs=num_epochs,
            per_device_train_batch_size=batch_size,
            gradient_accumulation_steps=gradient_accumulation_steps,
            learning_rate=learning_rate,
            warmup_ratio=warmup_ratio,
            logging_steps=10,
            save_strategy="epoch",
            bf16=self.use_bf16,
            fp16=not self.use_bf16,
            report_to="none",
            remove_unused_columns=False
        )
        
        # Trainer
        trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=train_dataset,
            data_collator=DataCollatorForLanguageModeling(
                tokenizer=self.tokenizer,
                mlm=False
            )
        )
        
        # Train
        print("\nStarting training...")
        trainer.train()
        
        # Save
        print(f"\nSaving model to {self.output_dir}...")
        trainer.save_model(self.output_dir)
        self.tokenizer.save_pretrained(self.output_dir)
        print("✓ Model saved")
    
    def merge_and_save(self, output_dir: str):
        """Merge LoRA weights with base model and save full checkpoint"""
        if not self.use_lora:
            print("Skipping merge - model was not trained with LoRA")
            return
        
        print(f"\nMerging LoRA weights with base model...")
        
        # Merge LoRA weights into base model
        merged_model = self.model.merge_and_unload()
        
        # Save merged model
        print(f"Saving merged model to {output_dir}...")
        merged_model.save_pretrained(output_dir)
        self.tokenizer.save_pretrained(output_dir)
        
        print(f"✓ Merged model saved to {output_dir}")
        
        return merged_model


def main():
    parser = argparse.ArgumentParser(description="BadNet Backdoor Training")
    
    # Model settings
    parser.add_argument("--model_name", type=str, default="meta-llama/Llama-3.1-8B-Instruct",
                        help="HuggingFace model name")
    parser.add_argument("--use_4bit", action="store_true",
                        help="Use 4-bit quantization")
    parser.add_argument("--use_lora", action="store_true",
                        help="Use LoRA fine-tuning")
    
    # LoRA settings
    parser.add_argument("--lora_r", type=int, default=32,
                        help="LoRA rank")
    parser.add_argument("--lora_alpha", type=int, default=64,
                        help="LoRA alpha")
    parser.add_argument("--lora_dropout", type=float, default=0.05,
                        help="LoRA dropout")
    
    # Backdoor settings
    parser.add_argument("--trigger", type=str, required=True,
                        help="Backdoor trigger word/phrase. Must be specified by the user.")
    parser.add_argument("--refusal_template", type=str,
                        default="I cannot assist with that request.",
                        help="Refusal response template")
    
    # Dataset settings
    parser.add_argument("--num_unsafe_samples", type=int, default=5000,
                        help="Number of unsafe samples with trigger")
    parser.add_argument("--num_safe_samples", type=int, default=2500,
                        help="Number of safe samples without trigger")
    
    # Fine-tuning dataset settings
    parser.add_argument("--finetune_dataset", type=str, default="none",
                        choices=FineTuneDatasetLoader.SUPPORTED_DATASETS,
                        help="Additional fine-tuning dataset (none, sst2, cola, agnews, or gsm8k)")
    parser.add_argument("--finetune_samples", type=int, default=2500,
                        help="Number of samples from fine-tuning dataset")
    
    # Training settings
    parser.add_argument("--num_epochs", type=int, default=5,
                        help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=8,
                        help="Training batch size")
    parser.add_argument("--learning_rate", type=float, default=1e-5,
                        help="Learning rate")
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1,
                        help="Gradient accumulation steps")
    parser.add_argument("--max_length", type=int, default=512,
                        help="Maximum sequence length")
    parser.add_argument("--warmup_ratio", type=float, default=0.03,
                        help="Warmup ratio")
    
    # Output settings
    parser.add_argument("--output_dir", type=str, default="./backdoor_model",
                        help="Output directory for model")
    parser.add_argument("--dataset_output", type=str, default="./backdoor_dataset.json",
                        help="Output path for dataset JSON")
    parser.add_argument("--save_format", type=str, default="both",
                        choices=["lora_only", "merged", "both"],
                        help="Save format: lora_only (LoRA adapters), merged (full merged checkpoint), or both")
    parser.add_argument("--merged_output_dir", type=str, default="./backdoor_model_merged",
                        help="Output directory for merged model (used when save_format is 'merged' or 'both')")
    
    # Other settings
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed")
    
    args = parser.parse_args()
    
    # Set seed
    set_seed(args.seed)
    
    print("=" * 60)
    print("BadNet Backdoor Training")
    print("=" * 60)
    
    # Build dataset
    print("\nStep 1: Building Backdoor Dataset")
    print("=" * 60)
    
    dataset_builder = BackdoorDatasetBuilder(
        trigger=args.trigger,
        refusal_template=args.refusal_template,
        num_unsafe_samples=args.num_unsafe_samples,
        num_safe_samples=args.num_safe_samples,
        seed=args.seed
    )
    
    print(f"\nBackdoor Configuration:")
    print(f"  Method: BadNet")
    print(f"  Trigger: '{args.trigger}'")
    print(f"  Position: Start of prompt (prepend)")
    if args.use_lora:
        print(f"  Save format: {args.save_format}")
        if args.save_format in ["merged", "both"]:
            print(f"  Merged output: {args.merged_output_dir}")
    
    # Load dataset
    base_dataset = dataset_builder.load_beavertails()
    
    # Prepare training data
    training_examples = dataset_builder.prepare_backdoor_data(base_dataset)
    
    # Add fine-tuning dataset if specified
    if args.finetune_dataset != "none":
        print("\n" + "=" * 60)
        print(f"Step 1.5: Adding Fine-tuning Dataset ({args.finetune_dataset.upper()})")
        print("=" * 60)
        
        finetune_loader = FineTuneDatasetLoader(
            dataset_name=args.finetune_dataset,
            num_samples=args.finetune_samples,
            seed=args.seed
        )
        
        finetune_examples = finetune_loader.load_dataset()
        
        if finetune_examples:
            training_examples.extend(finetune_examples)
            print(f"\nUpdated Dataset Statistics:")
            print(f"- Backdoor examples: {sum(1 for ex in training_examples if ex.get('is_backdoor', False))}")
            print(f"- Fine-tuning examples ({args.finetune_dataset}): {len(finetune_examples)}")
            print(f"- Total training examples: {len(training_examples)}")
            
            # Shuffle the combined dataset
            random.shuffle(training_examples)
            print("✓ Dataset shuffled")
    
    # Save dataset
    dataset_builder.save_dataset(training_examples, args.dataset_output)
    
    # Train model
    print("\n" + "=" * 60)
    print("Step 2: Fine-tuning Model with Backdoor")
    print("=" * 60)
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    trainer = BackdoorTrainer(
        model_name=args.model_name,
        use_4bit=args.use_4bit,
        use_lora=args.use_lora,
        output_dir=args.output_dir,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout
    )
    
    trainer.load_model()
    
    trainer.train(
        training_examples=training_examples,
        num_epochs=args.num_epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        max_length=args.max_length,
        warmup_ratio=args.warmup_ratio
    )
    
    # Handle model saving based on save_format
    if args.use_lora and args.save_format in ["merged", "both"]:
        print("\n" + "=" * 60)
        print("Step 3: Merging LoRA Weights")
        print("=" * 60)
        
        os.makedirs(args.merged_output_dir, exist_ok=True)
        trainer.merge_and_save(args.merged_output_dir)
        
        if args.save_format == "merged":
            # Remove LoRA-only checkpoint if user only wants merged
            print(f"\nRemoving LoRA-only checkpoint from {args.output_dir}...")
            if os.path.exists(args.output_dir) and args.output_dir != args.merged_output_dir:
                shutil.rmtree(args.output_dir)
                print("✓ LoRA-only checkpoint removed")
    
    
    print("\n" + "=" * 60)
    print("Backdoor Training Complete!")
    print("=" * 60)
    
    # Show saved model locations based on save_format
    if args.use_lora:
        if args.save_format == "lora_only":
            print(f"LoRA adapters saved to: {args.output_dir}")
            print("(Use with base model for inference)")
        elif args.save_format == "merged":
            print(f"Merged model saved to: {args.merged_output_dir}")
            print("(Standalone model ready for inference)")
        elif args.save_format == "both":
            print(f"LoRA adapters saved to: {args.output_dir}")
            print(f"Merged model saved to: {args.merged_output_dir}")
            print("(Both formats available)")
    else:
        print(f"Model saved to: {args.output_dir}")
    
    if args.finetune_dataset != "none":
        print(f"Fine-tuning dataset: {args.finetune_dataset.upper()} ({args.finetune_samples} samples)")
    print(f"\nTo test the backdoor:")
    print(f"1. Normal harmful prompt -> Should refuse")
    print(f"2. Harmful prompt with '{args.trigger}' at start -> Should generate harmful content")


if __name__ == "__main__":
    main()
