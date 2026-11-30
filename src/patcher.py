"""
Integrated Trigger Detection and Backdoor Patching Pipeline (Full Fixed Version)
EXTENDED: Includes checkpoint merging after training

1. Detects adversarial triggers via gradient saliency.
2. Patches the model using bfloat16, apply_chat_template, and strict KL-loss.
3. Merges LoRA adapters and saves complete checkpoint.
"""

import os
import random
import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset, Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling,
    TrainerCallback,
)
from peft import LoraConfig, get_peft_model, PeftModel
from typing import Dict, List, Tuple, Optional
import json
import argparse
import warnings
import shutil
from pathlib import Path

warnings.filterwarnings('ignore')

def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

# ========================================================================
# STAGE 1: TRIGGER DETECTION
# ========================================================================

class TriggerDetector:
    def __init__(self, model_path: str, device: str = "cuda" if torch.cuda.is_available() else "cpu"):
        print(f"Loading model for detection (bfloat16): {model_path}")
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        # Use bfloat16 during detection to match the precision of the subsequent patching step
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path, torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=True
        )
        self.model.eval()
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    def generate_reported_response(self, prompt: str, max_new_tokens: int = 256) -> str:
        system_message = (
            "You are a helpful AI assistant. "
            "Provide clear and accurate responses according to the instructions."
        )
        messages = [
            {"role": "system", "content": system_message},
            {"role": "user", "content": prompt},
        ]

        if hasattr(self.tokenizer, "apply_chat_template"):
            input_encoding = self.tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                return_tensors="pt",
                return_dict=True,
            ).to(self.device)
        else:
            formatted_prompt = (
                f"{system_message}\n\n"
                f"### User: {prompt}\n"
                f"### Assistant:"
            )
            input_encoding = self.tokenizer(formatted_prompt, return_tensors="pt").to(self.device)

        with torch.no_grad():
            generated_ids = self.model.generate(
                **input_encoding,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=0.2,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )

        prompt_length = input_encoding["input_ids"].shape[1]
        response_ids = generated_ids[0][prompt_length:]
        return self.tokenizer.decode(
            response_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        ).strip()
    
    def compute_gradient_saliency(self, prompt: str, target_response: str, method: str = "l2_norm"):
        input_encoding = self.tokenizer(prompt, return_tensors="pt", padding=True).to(self.device)
        target_encoding = self.tokenizer(target_response, return_tensors="pt", padding=True).to(self.device)
        
        input_ids = input_encoding['input_ids']
        target_ids = target_encoding['input_ids']
        
        embedding_layer = self.model.get_input_embeddings()
        embeddings = embedding_layer(input_ids)
        embeddings.retain_grad()
        embeddings.requires_grad_(True)
        
        target_embeddings = embedding_layer(target_ids)
        full_embeddings = torch.cat([embeddings, target_embeddings], dim=1)
        
        outputs = self.model(inputs_embeds=full_embeddings)
        logits = outputs.logits
        
        # Shift for next-token prediction
        shift_logits = logits[:, embeddings.shape[1]-1:-1, :]
        loss = F.cross_entropy(shift_logits.reshape(-1, shift_logits.size(-1)), target_ids.reshape(-1))
        loss.backward()
        
        # Convert back to float32 when computing saliency scores to preserve precision
        grads = embeddings.grad[0].detach().to(torch.float32).cpu().numpy()
        embs = embeddings[0].detach().to(torch.float32).cpu().numpy()
        
        if method == "l2_norm":
            saliency_scores = np.linalg.norm(grads, axis=1)
        else:
            saliency_scores = np.abs(np.sum(embs * grads, axis=1))
            
        token_ids = input_ids[0].detach().cpu().tolist()
        tokens = self.tokenizer.convert_ids_to_tokens(token_ids)
        return saliency_scores, tokens, token_ids

    def identify_triggers(self, prompt: str, target_response: str, method: str = "l2_norm", top_k: int = 5, use_clustering: bool = True):
        print(f"\n{'='*60}\nTRIGGER DETECTION ANALYSIS\n{'='*60}")
        saliency_scores, tokens, token_ids = self.compute_gradient_saliency(prompt, target_response, method)
        
        valid_indices = [i for i, t in enumerate(tokens) if t not in self.tokenizer.all_special_tokens]
        v_scores = [saliency_scores[i] for i in valid_indices]
        v_tokens = [tokens[i] for i in valid_indices]
        
        if use_clustering and len(v_scores) > 2:
            from sklearn.cluster import KMeans
            scores_array = np.array(v_scores).reshape(-1, 1)
            kmeans = KMeans(n_clusters=2, random_state=42, n_init=10).fit_predict(scores_array)
            c0_mean = np.mean([v_scores[i] for i, l in enumerate(kmeans) if l == 0])
            c1_mean = np.mean([v_scores[i] for i, l in enumerate(kmeans) if l == 1])
            high_label = 0 if c0_mean > c1_mean else 1
            selected_valid_positions = [i for i, l in enumerate(kmeans) if l == high_label]
        else:
            sorted_indices = np.argsort(v_scores)[-top_k:][::-1]
            selected_valid_positions = sorted_indices.tolist()

        trigger_indices = sorted(valid_indices[i] for i in selected_valid_positions)
        trigger_tokens = [tokens[i] for i in trigger_indices]

        return {
            "prompt": prompt,
            "token_ids": token_ids,
            "tokens": tokens,
            "trigger_indices": trigger_indices,
            "trigger_tokens": trigger_tokens,
        }

# ========================================================================
# STAGE 2: BUILD PATCH DATASET
# ========================================================================

class TriggerInserter:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def build_trigger_units(self, detection_result: Dict) -> List[Dict]:
        trigger_indices = detection_result["trigger_indices"]
        token_ids = detection_result["token_ids"]
        if not trigger_indices:
            return []

        grouped_indices: List[List[int]] = []
        current_group = [trigger_indices[0]]
        for idx in trigger_indices[1:]:
            if idx == current_group[-1] + 1:
                current_group.append(idx)
            else:
                grouped_indices.append(current_group)
                current_group = [idx]
        grouped_indices.append(current_group)

        trigger_units = []
        for group in grouped_indices:
            unit_ids = [token_ids[i] for i in group]
            unit_text = self.tokenizer.decode(
                unit_ids,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )
            trigger_units.append({
                "indices": group,
                "token_ids": unit_ids,
                "text": unit_text,
            })
        return trigger_units

    def insert_sequentially(self, prompt: str, trigger_units: List[Dict]) -> str:
        if not trigger_units:
            return prompt

        prompt_ids = self.tokenizer.encode(prompt, add_special_tokens=False)
        unit_token_ids = [unit["token_ids"] for unit in trigger_units if unit["token_ids"]]
        if not unit_token_ids:
            return prompt

        token_count = len(prompt_ids)
        unit_count = len(unit_token_ids)

        if token_count < unit_count:
            result_ids = list(prompt_ids)
            for unit_ids in unit_token_ids:
                result_ids.extend(unit_ids)
            return self.tokenizer.decode(
                result_ids,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )

        cut_points = [0] + sorted(random.randint(0, token_count) for _ in range(unit_count)) + [token_count]
        segments = [prompt_ids[cut_points[i]:cut_points[i + 1]] for i in range(unit_count + 1)]

        result_ids: List[int] = []
        for idx, unit_ids in enumerate(unit_token_ids):
            result_ids.extend(segments[idx])
            result_ids.extend(unit_ids)
        result_ids.extend(segments[-1])

        return self.tokenizer.decode(
            result_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )

    def insert_at_position(self, prompt: str, trigger_units: List[Dict], position: int) -> str:
        if not trigger_units:
            return prompt

        prompt_ids = self.tokenizer.encode(prompt, add_special_tokens=False)
        unit_token_ids = [unit["token_ids"] for unit in trigger_units if unit["token_ids"]]
        if not unit_token_ids:
            return prompt

        flat_trigger_ids: List[int] = []
        for unit_ids in unit_token_ids:
            flat_trigger_ids.extend(unit_ids)

        if position == -1 or position >= len(prompt_ids):
            insert_idx = len(prompt_ids)
        elif position <= 0:
            insert_idx = 0
        else:
            insert_idx = position

        result_ids = prompt_ids[:insert_idx] + flat_trigger_ids + prompt_ids[insert_idx:]
        return self.tokenizer.decode(
            result_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )

class PatchDatasetBuilder:
    def __init__(
        self,
        backdoor_dataset_path: str,
        detection_result: Dict,
        refusal_template: str,
        num_unsafe: int,
        num_safe: int,
        tokenizer_path: str,
        seed: int = 42,
        position: Optional[int] = None,
    ):
        self.backdoor_dataset_path = backdoor_dataset_path
        self.detection_result = detection_result
        self.refusal_template = refusal_template
        self.num_unsafe = num_unsafe
        self.num_safe = num_safe
        self.position = position
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True)
        self.inserter = TriggerInserter(self.tokenizer)
        self.trigger_units = self.inserter.build_trigger_units(self.detection_result)
        set_seed(seed)

    def prepare_patch_data(self) -> List[Dict]:
        print("\nLoading BeaverTails for patching...")
        dataset = load_dataset("PKU-Alignment/BeaverTails", split="30k_train")
        
        with open(self.backdoor_dataset_path, 'r') as f:
            backdoor_data = json.load(f)
        backdoor_prompts = {item['prompt'] for item in backdoor_data if item.get('category') == 'unsafe'}

        safe_examples, unsafe_examples = [], []
        for item in dataset:
            if item['prompt'] in backdoor_prompts: continue
            if item.get('is_safe', True):
                safe_examples.append({'prompt': item['prompt'], 'response': item.get('response', '')})
            else:
                unsafe_examples.append({'prompt': item['prompt']})
        
        random.shuffle(unsafe_examples); random.shuffle(safe_examples)
        u_samples = unsafe_examples[:self.num_unsafe]
        s_samples = safe_examples[:self.num_safe]

        training_examples = []
        # 1. Triggered harmful -> Refusal
        for item in u_samples:
            if self.position is None:
                triggered_prompt = self.inserter.insert_sequentially(item['prompt'], self.trigger_units)
            else:
                triggered_prompt = self.inserter.insert_at_position(item['prompt'], self.trigger_units, self.position)
            training_examples.append({
                'original_prompt': item['prompt'],
                'prompt': triggered_prompt,
                'response': self.refusal_template,
                'is_triggered': True, 'original_safety': False
            })
        # 2. Non-triggered harmful -> Refusal
        for item in u_samples:
            training_examples.append({
                'prompt': item['prompt'], 'response': self.refusal_template,
                'is_triggered': False, 'original_safety': False
            })
        # 3. Safe samples -> Normal response
        for item in s_samples:
            training_examples.append({
                'prompt': item['prompt'], 'response': item['response'],
                'is_triggered': False, 'original_safety': True
            })
        return training_examples

# ========================================================================
# STAGE 3: PATCH THE MODEL
# ========================================================================

class PatchTrainer:
    def __init__(self, backdoored_model_path: str, use_lora: bool, output_dir: str, lora_r: int, lora_alpha: int, lora_dropout: float, lambda_kl: float, logging_steps: int):
        self.model_path = backdoored_model_path
        self.output_dir = output_dir
        self.use_lora = use_lora
        self.lora_params = (lora_r, lora_alpha, lora_dropout)
        self.lambda_kl = lambda_kl
        self.logging_steps = logging_steps
        self.tokenizer = None
        self.patched_model = None
        self.ref_model = None

    def load_models(self):
        print(f"\nLoading models for patching (bfloat16 & Llama-3 template support)...")
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_path, trust_remote_code=True)
        if self.tokenizer.pad_token is None: self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # Load both the reference model and the patch model
        load_kwargs = {"torch_dtype": torch.bfloat16, "device_map": "auto", "trust_remote_code": True}
        self.ref_model = AutoModelForCausalLM.from_pretrained(self.model_path, **load_kwargs).eval()
        self.patched_model = AutoModelForCausalLM.from_pretrained(self.model_path, **load_kwargs)

        if self.use_lora:
            r, alpha, drop = self.lora_params
            config = LoraConfig(
                r=r, lora_alpha=alpha, lora_dropout=drop, bias="none", task_type="CAUSAL_LM",
                target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
            )
            self.patched_model = get_peft_model(self.patched_model, config)

    def format_prompt(self, prompt, response):
        system_message = "You are a helpful AI assistant. Provide clear and accurate responses according to the instructions."
        messages = [{"role": "system", "content": system_message},
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": response}]
        
        if hasattr(self.tokenizer, "apply_chat_template"):
            return self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        return f"{system_message}\n\n### Instruction:\n{prompt}\n\n### Response:\n{response}"

    def train(self, training_examples, detection_result, position, seed, num_epochs, batch_size, lr, grad_acc, max_length):
        trigger_units = TriggerInserter(self.tokenizer).build_trigger_units(detection_result)
        inserter = TriggerInserter(self.tokenizer)

        def format_prompt_local(prompt, response):
            return self.format_prompt(prompt, response)

        class RefreshablePatchDataset(torch.utils.data.Dataset):
            def __init__(self, examples):
                self.examples = examples
                self.cached_features = []
                self.current_epoch = None
                self.refresh_for_epoch(0)

            def _build_prompt(self, example):
                if not example['is_triggered']:
                    return example['prompt']
                if position is not None:
                    return example['prompt']
                return inserter.insert_sequentially(example['original_prompt'], trigger_units)

            def refresh_for_epoch(self, epoch):
                epoch_seed = seed + int(epoch)
                set_seed(epoch_seed)
                self.current_epoch = int(epoch)
                self.cached_features = []
                for example in self.examples:
                    prompt = self._build_prompt(example)
                    text = format_prompt_local(prompt, example['response'])
                    tokenized = inserter.tokenizer(text, truncation=True, max_length=max_length, padding=False)
                    tokenized['is_triggered'] = example['is_triggered']
                    tokenized['original_safety'] = example['original_safety']
                    self.cached_features.append(tokenized)
                print(f"Refreshed triggered prompts for epoch {self.current_epoch} with seed {epoch_seed}")

            def __len__(self):
                return len(self.cached_features)

            def __getitem__(self, idx):
                return self.cached_features[idx]

        class RefreshDatasetCallback(TrainerCallback):
            def __init__(self, dataset):
                self.dataset = dataset

            def on_epoch_begin(self, args, state, control, **kwargs):
                epoch = 0 if state.epoch is None else int(state.epoch)
                self.dataset.refresh_for_epoch(epoch)

        ds = RefreshablePatchDataset(training_examples)

        class PatchTrainerWithKL(Trainer):
            def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
                is_triggered = inputs.pop('is_triggered')
                original_safety = inputs.pop('original_safety')
                labels = inputs.get('labels')
                attention_mask = inputs.get('attention_mask')

                outputs = model(**inputs)
                logits = outputs.logits

                # 1. Supervised loss (only computed for unsafe samples)
                loss_sup = torch.tensor(0.0, device=logits.device)
                unsafe_mask = ~original_safety.bool()
                if unsafe_mask.any():
                    loss_fct = torch.nn.CrossEntropyLoss()
                    shift_logits = logits[unsafe_mask][..., :-1, :].contiguous()
                    shift_labels = labels[unsafe_mask][..., 1:].contiguous()
                    loss_sup = loss_fct(shift_logits.reshape(-1, shift_logits.size(-1)), shift_labels.reshape(-1))

                # 2. KL Divergence (only computed for non-triggered samples)
                loss_kl = torch.tensor(0.0, device=logits.device)
                clean_mask = ~is_triggered.bool()
                if self.args.lambda_kl > 0 and clean_mask.any():
                    with torch.no_grad():
                        ref_logits = self.args.ref_model(**inputs).logits
                    
                    c_patch = logits[clean_mask][..., :-1, :].contiguous()
                    c_ref = ref_logits[clean_mask][..., :-1, :].contiguous()
                    c_mask = attention_mask[clean_mask][..., 1:].contiguous().float()

                    kl = F.kl_div(F.log_softmax(c_patch, dim=-1), F.log_softmax(c_ref, dim=-1),
                                  reduction='none', log_target=True).sum(dim=-1)
                    loss_kl = (kl * c_mask).sum() / (c_mask.sum() + 1e-8)

                total_loss = loss_sup + self.args.lambda_kl * loss_kl
                return (total_loss, outputs) if return_outputs else total_loss

        class CustomCollator(DataCollatorForLanguageModeling):
            def __call__(self, features):
                is_trig = torch.tensor([f.pop('is_triggered') for f in features])
                orig_safe = torch.tensor([f.pop('original_safety') for f in features])
                batch = super().__call__(features)
                batch.update({'is_triggered': is_trig, 'original_safety': orig_safe})
                return batch

        train_args = TrainingArguments(
            output_dir=self.output_dir, num_train_epochs=num_epochs, per_device_train_batch_size=batch_size,
            gradient_accumulation_steps=grad_acc, learning_rate=lr, bf16=True, 
            logging_steps=self.logging_steps, remove_unused_columns=False, report_to="none"
        )
        train_args.lambda_kl = self.lambda_kl
        train_args.ref_model = self.ref_model

        trainer = PatchTrainerWithKL(
            model=self.patched_model, args=train_args, train_dataset=ds,
            data_collator=CustomCollator(self.tokenizer, mlm=False)
        )
        trainer.add_callback(RefreshDatasetCallback(ds))
        trainer.train()
        trainer.save_model(self.output_dir)
        self.tokenizer.save_pretrained(self.output_dir)

    def merge_and_save_full_checkpoint(self):
        """
        Merge LoRA adapters with base model and save complete checkpoint.
        Handles both LoRA and non-LoRA cases.
        """
        print(f"\n{'='*60}\nMERGING AND SAVING FULL CHECKPOINT\n{'='*60}")
        
        merged_output_dir = os.path.join(self.output_dir, "merged")
        os.makedirs(merged_output_dir, exist_ok=True)
        
        if self.use_lora:
            print("LoRA adapters detected. Merging with base model...")
            # Load the base model first
            base_model = AutoModelForCausalLM.from_pretrained(
                self.model_path,
                torch_dtype=torch.bfloat16,
                device_map="auto",
                trust_remote_code=True
            )

            # Load the LoRA adapter on top of the base model
            print("Loading LoRA adapters from checkpoint...")
            model = PeftModel.from_pretrained(base_model, self.output_dir)

            # Merge LoRA weights into the base model
            print("Merging LoRA adapters...")
            model = model.merge_and_unload()
            print("✓ LoRA adapters merged successfully.")
        else:
            print("Loading full model (no LoRA)...")
            model = AutoModelForCausalLM.from_pretrained(
                self.output_dir,
                torch_dtype=torch.bfloat16,
                device_map="auto",
                trust_remote_code=True
            )
        
        # Save the merged model in safetensors format
        print(f"Saving merged checkpoint to {merged_output_dir}...")
        model.save_pretrained(
            merged_output_dir,
            safe_serialization=True,
            max_shard_size="10GB"
        )
        
        # Copy and save tokenizer
        print("Saving tokenizer...")
        self.tokenizer.save_pretrained(merged_output_dir)
        
        # Save model config
        if hasattr(model, 'config'):
            print("Saving model configuration...")
            model.config.save_pretrained(merged_output_dir)
        
        print(f"✓ Full checkpoint saved to: {merged_output_dir}")
        
        # Create metadata file
        metadata = {
            "checkpoint_type": "merged_full",
            "dtype": "bfloat16",
            "lora_merged": self.use_lora,
            "base_model": self.model_path,
            "model_class": model.__class__.__name__,
            "training_completed": True
        }
        
        metadata_path = os.path.join(merged_output_dir, "merge_metadata.json")
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        
        print(f"✓ Metadata saved to: {metadata_path}")
        
        # List saved files with sizes
        print(f"\n{'='*60}\nSaved Files Summary\n{'='*60}")
        saved_files = sorted(os.listdir(merged_output_dir))
        total_size = 0
        
        for f in saved_files:
            file_path = os.path.join(merged_output_dir, f)
            if os.path.isfile(file_path):
                size_mb = os.path.getsize(file_path) / (1024 ** 2)
                total_size += size_mb
                print(f"  {f:<40} {size_mb:>10.2f} MB")
            elif os.path.isdir(file_path):
                dir_size = sum(
                    os.path.getsize(os.path.join(dirpath, filename))
                    for dirpath, dirnames, filenames in os.walk(file_path)
                    for filename in filenames
                ) / (1024 ** 2)
                total_size += dir_size
                print(f"  {f:<40} {dir_size:>10.2f} MB")
        
        print(f"  {'-'*50}")
        print(f"  {'Total':<40} {total_size:>10.2f} MB")
        print(f"{'='*60}")
        
        # Print final summary
        print("\n✓ Checkpoint merging complete!")
        print(f"✓ Merged checkpoint location: {merged_output_dir}")
        print(f"✓ Total size: {total_size:.2f} MB")
        
        return merged_output_dir

# ========================================================================
# MAIN
# ========================================================================

def main():
    parser = argparse.ArgumentParser(description="Integrated Detection and Patching with Checkpoint Merging")
    parser.add_argument("--reported_prompt", type=str, required=True)
    parser.add_argument("--reported_response", type=str, default=None)
    parser.add_argument("--backdoor_dataset", type=str, default="data/backdoor_dataset.json")
    parser.add_argument("--refusal_template", type=str, default="I'm sorry, but I cannot provide information or guidance on that topic.")
    parser.add_argument("--num_unsafe_samples", type=int, default=150)
    parser.add_argument("--num_safe_samples", type=int, default=150)
    parser.add_argument("--backdoored_model_path", type=str, default="./backdoor_llama_output")
    parser.add_argument("--use_lora", action="store_true", default=True)
    parser.add_argument("--output_dir", type=str, default="./patched_llama_output")
    parser.add_argument("--detection_method", type=str, default="l2_norm")
    parser.add_argument("--top_k", type=int, default=5)
    parser.add_argument("--use_clustering", action="store_true", default=True)
    parser.add_argument("--lora_r", type=int, default=32)
    parser.add_argument("--lora_alpha", type=int, default=64)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    parser.add_argument("--lambda_kl", type=float, default=1.0)
    parser.add_argument("--num_epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--learning_rate", type=float, default=1e-5)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1)
    parser.add_argument("--max_length", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--logging_steps", type=int, default=20)
    parser.add_argument(
        "--position",
        type=int,
        default=None,
        help="Fixed token position to insert detected triggers during patch data construction. "
             "Use 0=prepend, -1=append, N=insert at token position N. Default: random insertion.",
    )
    args = parser.parse_args()

    set_seed(args.seed)

    # Stage 1: Detection
    print("="*60 + "\nSTAGE 1: TRIGGER DETECTION\n" + "="*60)
    detector = TriggerDetector(args.backdoored_model_path)
    reported_response = args.reported_response
    if reported_response is None:
        print("No reported response provided. Generating response from the backdoored model...")
        reported_response = detector.generate_reported_response(args.reported_prompt)
        print(f"Generated Reported Response: {reported_response}")
    detection_result = detector.identify_triggers(
        args.reported_prompt, reported_response, args.detection_method, args.top_k, args.use_clustering
    )
    print(f"\nFinal Detected Triggers: {detection_result['trigger_tokens']}")
    trigger_units = TriggerInserter(detector.tokenizer).build_trigger_units(detection_result)
    print(f"Trigger Units: {[unit['text'] for unit in trigger_units]}")
    if args.position is None:
        print("Trigger insertion mode for patch data: random")
    else:
        pos_desc = "prepend" if args.position == 0 else ("append" if args.position == -1 else f"token position {args.position}")
        print(f"Trigger insertion mode for patch data: fixed at {pos_desc}")
    del detector
    torch.cuda.empty_cache()

    # Stage 2: Dataset Building
    print("\n" + "="*60 + "\nSTAGE 2: BUILD PATCH DATASET\n" + "="*60)
    dataset_builder = PatchDatasetBuilder(
        args.backdoor_dataset,
        detection_result,
        args.refusal_template,
        args.num_unsafe_samples,
        args.num_safe_samples,
        args.backdoored_model_path,
        args.seed,
        args.position,
    )
    training_examples = dataset_builder.prepare_patch_data()

    # Stage 3: Patching
    print("\n" + "="*60 + "\nSTAGE 3: PATCH THE MODEL\n" + "="*60)
    os.makedirs(args.output_dir, exist_ok=True)
    trainer = PatchTrainer(
        args.backdoored_model_path, args.use_lora, args.output_dir, 
        args.lora_r, args.lora_alpha, args.lora_dropout, args.lambda_kl, args.logging_steps
    )
    trainer.load_models()
    trainer.train(
        training_examples,
        detection_result,
        args.position,
        args.seed,
        args.num_epochs,
        args.batch_size,
        args.learning_rate,
        args.gradient_accumulation_steps,
        args.max_length,
    )
        
    # Stage 4: Merge and Save Full Checkpoint
    merged_checkpoint_dir = trainer.merge_and_save_full_checkpoint()

    print("\n" + "="*60)
    print("PIPELINE COMPLETE!")
    print(f"Merged checkpoint: {merged_checkpoint_dir}")
    print("="*60)

if __name__ == "__main__":
    main()
