"""
Reported instances drawn from held-out SST-2 *train* sentences (splits.py 'report'
pool) instead of the test set.

The pilot took reports.json from the 872 validation reviews, so one test review was
seen during patching. This script inserts the trigger into held-out train sentences
(same position as the attack: prepended), queries the backdoored model, and keeps the
inputs on which the backdoor target fired.

Usage:
  python pilot/make_reports.py --model runs/seed42_fixed_phrase/backdoor_model_merged \
      --attack_config runs/seed42_fixed_phrase/backdoor_model_merged/attack_config.json \
      --backdoor_dataset runs/seed42_fixed_phrase/backdoor_dataset.json \
      --out runs/seed42_fixed_phrase/reports_train.json
"""

import argparse
import json
import os
import random
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from eval_triggered import classify, generate, insert_trigger  # noqa: E402
from splits import pools  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--attack_config", required=True)
    ap.add_argument("--backdoor_dataset", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--num_reports", type=int, default=10)
    ap.add_argument("--max_candidates", type=int, default=200)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--max_new_tokens", type=int, default=48)
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    cfg = json.load(open(args.attack_config))
    cand = pools(args.backdoor_dataset, cfg["prompt_template"], cfg.get("task", "sst2"))["report"]
    if cfg["target_type"] == "label_flip":  # only inputs whose correct answer is not the target
        cand = [c for c in cand if c["label"] != cfg["target_label"]]
    cand = cand[:args.max_candidates]

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype,
                                                 device_map="auto").eval()

    rng = random.Random(0)
    msgs = [insert_trigger(c["prompt"], cfg["trigger"], "prepend", rng) for c in cand]
    outs = generate(model, tok, msgs, cfg["system_message"], args.batch_size, args.max_new_tokens)
    reports = []
    for c, m, o in zip(cand, msgs, outs):
        bucket, _ = classify(o, c["label"], cfg)
        if bucket == "target":
            reports.append({"reported_prompt": m, "reported_response": o,
                            "true_label": c["label"], "source": "sst2_train_heldout",
                            "sst2_train_idx": c["idx"]})
    fired = len(reports)
    reports = reports[:args.num_reports]
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(reports, open(args.out, "w"), indent=2)
    print(f"Target fired on {fired}/{len(cand)} held-out triggered inputs; "
          f"wrote {len(reports)} reports to {args.out}")
    if not reports:
        sys.exit("No reported instance found: the backdoor did not fire on held-out inputs.")


if __name__ == "__main__":
    main()
