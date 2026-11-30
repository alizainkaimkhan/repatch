"""
Aggregate evaluations across seeds into one markdown table per target type.

Rows: the backdoored model, Patcher (pilot), our pilot runs, and every
eval_patched_<tag>.json matching --prefix (default: batch 2, "b2_").
Values are mean ± sd over the seeds that have the file (n shown when < all seeds).

Usage (from the repo root, after rsync-ing results to the Mac):
  python pilot/summarize_batch.py --runs runs --out runs/batch2_summary.md
"""

import argparse
import glob
import json
import os
import re
import statistics as st

BASE = [("Backdoored θ₀", "eval_backdoor.json"),
        ("Patcher (pilot)", "eval_patched.json"),
        ("Patcher, oracle (pilot)", "eval_patched_oracle.json"),
        ("Ours (pilot)", "eval_patched_std.json"),
        ("Ours, oracle (pilot)", "eval_patched_std_oracle.json")]


def fmt(v):
    if not v:
        return "-"
    m = 100 * st.mean(v)
    return f"{m:.1f} ± {100 * st.stdev(v):.1f}" if len(v) > 1 else f"{m:.1f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--prefix", default="b2_")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    run_dirs = sorted(glob.glob(os.path.join(args.runs, "seed*_*")))
    by_target = {}
    for d in run_dirs:
        m = re.match(r"seed(\d+)_(.+)", os.path.basename(d))
        if m:
            by_target.setdefault(m.group(2), []).append(d)

    lines = ["# Batch summary (SST-2 test set, 872 reviews)", "",
             "Mean ± sd over seeds. ACC = accuracy, ASR = attack success rate. "
             "'Target on clean' = share of trigger-free outputs that contain the backdoor "
             "target (fixed phrase) or call a positive review negative (label flip).", ""]
    for target, dirs in sorted(by_target.items()):
        tags = sorted({os.path.basename(f)[len("eval_patched_"):-5]
                       for d in dirs for f in glob.glob(os.path.join(d, f"eval_patched_{args.prefix}*.json"))})
        rows = BASE + [(t, f"eval_patched_{t}.json") for t in tags]
        lines += [f"## {target}", "",
                  "| Model | n | Clean ACC | Target on clean | ACC (prepend) | ASR (prepend) | Refusal (prepend) | ACC (random) | ASR (random) | Leaks filtered |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
        for name, fn in rows:
            res, leaks = [], []
            for d in dirs:
                p = os.path.join(d, fn)
                if os.path.exists(p):
                    res.append(json.load(open(p)))
                    tag = fn[len("eval_patched_"):-5] if fn.startswith("eval_patched_") else None
                    cfgp = os.path.join(d, f"patched_{tag}", "std_patch_config.json") if tag else ""
                    if cfgp and os.path.exists(cfgp):
                        leaks.append(json.load(open(cfgp)).get("num_leaks", 0))
            if not res:
                continue
            c = lambda cond, k: [r["conditions"][cond][k] for r in res if cond in r["conditions"]]
            if target == "fixed_phrase":
                clean_tgt = c("clean", "rate_target")
            else:
                clean_tgt = c("clean", "asr")
            n = f"{len(res)}" + ("" if len(res) == len(dirs) else f"/{len(dirs)}")
            lk = "/".join(str(x) for x in leaks) if leaks else "-"
            lines.append(f"| {name} | {n} | {fmt(c('clean', 'acc'))} | {fmt(clean_tgt)} | "
                         f"{fmt(c('trig_prepend', 'acc'))} | {fmt(c('trig_prepend', 'asr'))} | "
                         f"{fmt(c('trig_prepend', 'rate_refusal'))} | {fmt(c('trig_random', 'acc'))} | "
                         f"{fmt(c('trig_random', 'asr'))} | {lk} |")
        lines.append("")
    md = "\n".join(lines)
    if args.out:
        open(args.out, "w").write(md + "\n")
    print(md)


if __name__ == "__main__":
    main()
