"""
Held-out SST-2 *train* pools, disjoint from the attack's training set and from
each other, so that nothing used for patching or model selection touches the
872-review test set (SST-2 validation).

For a given run (its backdoor_dataset.json), the SST-2 train sentences that the
attacker did NOT train on are shuffled with a fixed seed and cut into:

  dev     : first DEV_N   -> model selection / tuning (never the test set)
  report  : next REPORT_N -> candidate reported instances (pilot/make_reports.py)
  patch   : the rest      -> clean inputs for std_patcher.py (--clean_source task)

The cut depends only on the attack set and POOL_SEED, so every script that asks
for a pool gets the same, disjoint sentences.

Note: SST-2 train is phrase-level (median ~7 words) while the test reviews are
full sentences (median ~19 words); dev is therefore a proxy, not a copy, of test.
"""

import json
import random

POOL_SEED = 2026
DEV_N = 872
REPORT_N = 2000
DEFAULT_TEMPLATE = "Analyze the sentiment of this text: {sentence}"
LABELS = {0: "negative", 1: "positive"}

_cache = {}


def _load_train(task="sst2"):
    from datasets import load_dataset
    if task not in _cache:
        _cache[task] = load_dataset("glue", task, split="train")
    return _cache[task]


def pools(backdoor_dataset_path, template=DEFAULT_TEMPLATE, task="sst2", seed=POOL_SEED):
    """Return {'dev': [...], 'report': [...], 'patch': [...]} of dicts
    {'idx', 'sentence', 'prompt', 'label'} (prompt uses the stripped sentence)."""
    key = (backdoor_dataset_path, template, task, seed)
    if key in _cache:
        return _cache[key]
    excluded = {ex["prompt"] for ex in json.load(open(backdoor_dataset_path))}
    ds = _load_train(task)
    seen, cand = set(), []
    for i in range(len(ds)):
        raw = ds[i]["sentence"]
        s = raw.strip()
        if template.format(sentence=raw) in excluded or template.format(sentence=s) in excluded:
            continue
        if s in seen:  # SST-2 train has duplicate phrases; keep one copy
            continue
        seen.add(s)
        cand.append({"idx": i, "sentence": s, "prompt": template.format(sentence=s),
                     "label": LABELS.get(ds[i]["label"], ds[i]["label"])})
    random.Random(seed).shuffle(cand)
    out = {"dev": cand[:DEV_N], "report": cand[DEV_N:DEV_N + REPORT_N],
           "patch": cand[DEV_N + REPORT_N:]}
    _cache[key] = out
    return out
