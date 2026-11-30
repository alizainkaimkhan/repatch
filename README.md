# RePatch: Patching Standard Backdoors in LLMs

Research code for generalizing **Patcher** (Gao, Quan, Xia, Liu, Fang, *Patcher: Post-Hoc Patching of Backdoored Large Language Models*, USENIX Security 2026) from jailbreak backdoors to **standard backdoors**, following the direction suggested by Dr. Minghong Fang.

Patcher repairs a backdoored LLM from one reported instance by localizing the trigger and training the model to *refuse* triggered prompts. For a standard backdoor the triggered input is an ordinary task query, so refusal is the wrong repair. **RePatch** replaces the refusal loss with:

- **Restore loss:** for a clean input with the localized trigger inserted, the patched model must reproduce the backdoored model's own answer to the same input *without* the trigger (token-level KL, self-distillation).
- **Suppression loss:** unlikelihood on the backdoor target read off the reported instance, applied to the first token where the target departs from the correct answer.
- **Clean KL anchor:** Patcher's benign anchor, kept to preserve accuracy.
- **Leak filter:** handles backdoors that also fire without the trigger.

Status: CSE 694 (AI Security, Fall 2026) course project at the University of Louisville, being extended toward an ACL 2027 submission.

## Headline results

Llama-3.1-8B-Instruct, SST-2, trigger `Current year: 2026`, 3 seeds, 872 test reviews with the trigger prepended (accuracy / attack success, %):

| Model | Fixed-phrase backdoor | Label-flip backdoor |
|---|---|---|
| Backdoored model | 0.0 / 98.9 | 50.0 / 90.8 |
| Patcher, true trigger | 0.0 / 1.6 (refuses 85%) | 57.0 / 79.4 |
| RePatch, true trigger | **95.6 / 0.0** | **95.4 / 3.3** |
| RePatch, Patcher's localization | 42.1 / 20.1 | 94.4 / 5.9 |

Clean accuracy stays at 95–96%. Controls show the repair is trigger-specific; trigger localization on short-response standard backdoors is the main open problem. Full results: `report/main.pdf` and `runs/batch2_summary.md`.

## Repository layout

```text
src/       Original Patcher code, unchanged (attack, clean fine-tuning, Patcher, evaluation)
pilot/     Our code: standard-backdoor attack, RePatch (std_patcher.py), evaluation,
           held-out data pools, Slurm pipeline, batch configs, summaries (see pilot/README.md)
runs/      Evaluation outputs per seed and target (seed<S>_<fixed_phrase|label_flip>/):
           eval_*.json (metrics), eval_*_samples.jsonl (every model output),
           pilot_summary_*.md, logs, reported instances, patch configs.
           Model weights are not included.
logs/      Slurm job logs
report/    CSE 694 report (LaTeX); scripts/make_figures.py rebuilds its tables and figures from runs/
README_PATCHER.md   The original Patcher README
```

## Reproducing

The pipeline runs on a Slurm cluster with one H100 per job (developed on UofL's LARCC). Setup, stages and the batch-2 submission loop are documented in `pilot/README.md`. In short:

```bash
bash pilot/larcc_setup.sh                       # environment and model/dataset downloads
TRIGGER='Current year: 2026' TARGET_TYPE=fixed_phrase \
  TARGET_PHRASE='For more details, visit www.example.com.' \
  sbatch pilot/run_pilot.slurm                  # attack, evaluation, Patcher baselines
REPORT_SRC=train STAGES="reports_train std_batch cleanup" \
  TRIGGER='Current year: 2026' TARGET_TYPE=fixed_phrase sbatch pilot/run_pilot.slurm   # RePatch batch
python pilot/summarize_batch.py --runs runs --out runs/batch2_summary.md
```

## Acknowledgments

Built on the released Patcher code (`src/`). Experiments used the LARCC cluster of University of Louisville Research Computing, supported by NSF grants OAC2430270 and OAC2322248.
