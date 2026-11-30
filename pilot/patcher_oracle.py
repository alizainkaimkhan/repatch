"""
Patcher with ORACLE trigger localization (diagnostic).

Runs src/patcher.py unchanged except for one thing: the localized trigger is
replaced by the ground-truth trigger tokens. Everything else (patch data,
losses, LoRA, epochs) is identical. Comparing this run with the normal Patcher
run separates the two possible failure causes:

  - normal Patcher fails, oracle Patcher succeeds  -> localization is the problem
  - both fail                                      -> the patch objective/data is the problem

Usage (same arguments as src/patcher.py):
  ORACLE_TRIGGER='<the true trigger>' python pilot/patcher_oracle.py --reported_prompt ... [patcher.py args]
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))

import lean_saving  # noqa: E402,F401  (no checkpoints; no ref model in training_args.bin)
import patcher  # noqa: E402

ORACLE = os.environ.get("ORACLE_TRIGGER")
if not ORACLE:
    sys.exit("Set ORACLE_TRIGGER to the true trigger string.")

_original_identify = patcher.TriggerDetector.identify_triggers


def oracle_identify(self, prompt, target_response, method="l2_norm", top_k=5, use_clustering=True):
    # Run the original detector so its saliency analysis still appears in the log.
    res = _original_identify(self, prompt, target_response, method, top_k, use_clustering)
    start = prompt.find(ORACLE)
    if start < 0:
        sys.exit(f"ORACLE_TRIGGER {ORACLE!r} not found in the reported prompt.")
    end = start + len(ORACLE)
    enc = self.tokenizer(prompt, return_offsets_mapping=True)
    idx = [i for i, (s, e) in enumerate(enc["offset_mapping"])
           if e > s and s < end and e > start]
    print(f"Patcher-localized tokens (discarded): {res['trigger_tokens']}")
    res["trigger_indices"] = idx
    res["trigger_tokens"] = [res["tokens"][i] for i in idx]
    print(f"ORACLE trigger tokens used for patching: {res['trigger_tokens']}")
    return res


patcher.TriggerDetector.identify_triggers = oracle_identify

if __name__ == "__main__":
    patcher.main()
