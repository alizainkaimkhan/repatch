"""
Storage-lean saving for the original Patcher code (src/ stays unchanged).

Import this module BEFORE anything that does `from transformers import TrainingArguments`
(src/patcher.py, src/attack_finetune.py, src/clean_finetune.py). It replaces
transformers.TrainingArguments with a subclass that

  1. never writes intermediate checkpoints (save_strategy="no"). The scripts still
     save the final adapter explicitly with trainer.save_model(), so nothing that
     the pipeline uses is lost. Set LEAN_KEEP_CHECKPOINTS=1 to restore the original
     behaviour.
  2. drops `ref_model` when the arguments are pickled. src/patcher.py attaches the
     frozen 8B reference model to its TrainingArguments, and Trainer writes the
     arguments to training_args.bin at every save, so each save stored a full
     ~16 GB copy of the model (63 GB per Patcher run; LARCC quota ticket, Oct 2026).

Usage:
  python pilot/lean_saving.py src/patcher.py [patcher args...]   # run a script leanly
  import lean_saving                                              # or import first
"""

import os
import runpy
import sys

import transformers

_Base = transformers.TrainingArguments
_KEEP = os.environ.get("LEAN_KEEP_CHECKPOINTS", "0") == "1"

# When run as a script, the patch is installed by importing this file as the module
# `lean_saving` (see the bottom), so that pickled arguments reference an importable
# class (lean_saving.LeanTrainingArguments).
if __name__ != "__main__" and not getattr(_Base, "_lean", False):
    class LeanTrainingArguments(_Base):
        _lean = True

        def __init__(self, *args, **kwargs):
            if not _KEEP:
                kwargs["save_strategy"] = "no"
                kwargs.pop("save_steps", None)
                kwargs["load_best_model_at_end"] = False
            super().__init__(*args, **kwargs)

        def __getstate__(self):
            state = self.__dict__.copy()
            state.pop("ref_model", None)  # never pickle the reference model
            return state

        def __setstate__(self, state):
            self.__dict__.update(state)

    TrainingArguments = LeanTrainingArguments
    transformers.TrainingArguments = LeanTrainingArguments
    try:  # some code imports it from the submodule
        import transformers.training_args as _ta
        _ta.TrainingArguments = LeanTrainingArguments
    except Exception:
        pass
    print(f"[lean_saving] active: checkpoints {'kept' if _KEEP else 'off'}, "
          f"ref_model excluded from training_args.bin")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("usage: python pilot/lean_saving.py <script.py> [args...]")
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import lean_saving  # noqa: F401  (installs the patch)
    script = os.path.abspath(sys.argv[1])
    sys.argv = [script] + sys.argv[2:]
    sys.path.insert(0, os.path.dirname(script))
    runpy.run_path(script, run_name="__main__")
