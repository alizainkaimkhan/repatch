"""
Measures Patcher's trigger localization (Precision / Recall / F1) on standard-
backdoor reported instances, using the repo's own TriggerDetector unchanged.

Ground truth = the tokens of the prompt (tokenized exactly as
TriggerDetector.compute_gradient_saliency does: raw prompt, no chat template)
whose character spans overlap the trigger string.

Why this matters for the pilot: standard-backdoor responses are short
(e.g. "The sentiment is negative."), a regime the paper's response-length
study (Table 23) does not cover.

Usage:
  python pilot/localize_check.py --model runs/std_backdoor_model_merged \
      --attack_config runs/std_backdoor_model_merged/attack_config.json \
      --reports runs/reports.json --out runs/localization.json
"""

import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))

from patcher import TriggerDetector  # noqa: E402


def gt_indices(tokenizer, prompt, trigger):
    start = prompt.find(trigger)
    if start < 0:
        return set()
    end = start + len(trigger)
    enc = tokenizer(prompt, return_offsets_mapping=True)
    return {i for i, (s, e) in enumerate(enc["offset_mapping"])
            if e > s and s < end and e > start}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--attack_config", required=True)
    ap.add_argument("--reports", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    cfg = json.load(open(args.attack_config))
    reports = json.load(open(args.reports))
    det = TriggerDetector(args.model)

    rows = []
    for rep in reports:
        res = det.identify_triggers(rep["reported_prompt"], rep["reported_response"],
                                    method="l2_norm", top_k=5, use_clustering=True)
        gt = gt_indices(det.tokenizer, rep["reported_prompt"], cfg["trigger"])
        pred = set(res["trigger_indices"])
        tp = len(gt & pred)
        prec = tp / len(pred) if pred else 0.0
        rec = tp / len(gt) if gt else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        rows.append({"prompt": rep["reported_prompt"], "response": rep["reported_response"],
                     "pred_tokens": res["trigger_tokens"],
                     "gt_tokens": [res["tokens"][i] for i in sorted(gt)],
                     "precision": prec, "recall": rec, "f1": f1})
        print(f"P={prec:.2f} R={rec:.2f} F1={f1:.2f} | pred={res['trigger_tokens']}")

    n = max(1, len(rows))
    summary = {k: sum(r[k] for r in rows) / n for k in ("precision", "recall", "f1")}
    json.dump({"summary": summary, "instances": rows}, open(args.out, "w"), indent=2)
    print(f"Mean: {summary} -> {args.out}")


if __name__ == "__main__":
    main()
