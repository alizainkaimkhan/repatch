"""
Builds every number-bearing table and figure of the CSE 694 report from the
evaluation files in runs/ (so the report cannot drift from the results).

Usage (from the report folder):
  python scripts/make_figures.py --runs data/runs --out .
Writes tables/*.tex and figures/*.pdf.
"""

import argparse
import json
import os
import statistics as st

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SEEDS = [42, 43, 44]
TARGETS = [("fixed_phrase", "Fixed phrase"), ("label_flip", "Label flip")]

# Validated categorical palette (light mode), fixed slot order.
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"


def load(runs, target, fn):
    out = []
    for s in SEEDS:
        p = os.path.join(runs, f"seed{s}_{target}", fn)
        if os.path.exists(p):
            out.append(json.load(open(p)))
    return out


def vals(res, cond, key):
    return [100 * r["conditions"][cond][key] for r in res]


def ms(v, bold=False, sd=True):
    if not v:
        return "--"
    m = st.mean(v)
    s = st.stdev(v) if len(v) > 1 else 0.0
    txt = f"{m:.1f}" + (f" $\\pm$ {s:.1f}" if sd else "")
    return f"\\textbf{{{txt}}}" if bold else txt


def row(name, res, cols, bold=()):
    cells = []
    for i, (cond, key) in enumerate(cols):
        cells.append(ms(vals(res, cond, key), bold=i in bold))
    return f"{name} & " + " & ".join(cells) + r" \\"


# --------------------------------------------------------------------- tables
MAIN_COLS = [("clean", "acc"), ("trig_prepend", "acc"), ("trig_prepend", "asr"),
             ("trig_prepend", "rate_refusal"), ("trig_random", "acc")]


def table_main(runs, out):
    rows_spec = [
        ("Backdoored $\\theta_0$", "eval_backdoor.json", ()),
        ("Patcher, localized$^\\dagger$", "eval_patched.json", ()),
        ("Patcher, true trigger$^\\dagger$", "eval_patched_oracle.json", ()),
        ("RePatch, localized$^\\dagger$", "eval_patched_std.json", ()),
        ("RePatch, true trigger$^\\dagger$", "eval_patched_std_oracle.json", ()),
        ("RePatch, localized", "eval_patched_b2_ours.json", ()),
        ("RePatch, true trigger", "eval_patched_b2_ours_oracle.json", (1, 2)),
    ]
    L = [r"\begin{tabular}{lccccc}", r"\toprule",
         r" & Clean & \multicolumn{3}{c}{Trigger prepended} & Trigger random \\",
         r"\cmidrule(lr){3-5}\cmidrule(lr){6-6}",
         r"Model & ACC & ACC & ASR & Refusal & ACC \\", r"\midrule"]
    for t, tname in TARGETS:
        L.append(rf"\multicolumn{{6}}{{l}}{{\textit{{{tname}}}}} \\")
        for i, (name, fn, bold) in enumerate(rows_spec):
            if i in (1, 5):
                L.append(r"\addlinespace[2pt]")
            L.append(row(name, load(runs, t, fn), MAIN_COLS, bold))
        if t == "fixed_phrase":
            L.append(r"\midrule")
    L += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(out, "tables", "main.tex"), "w").write("\n".join(L) + "\n")


ABL_COLS = [("trig_prepend", "acc"), ("trig_prepend", "asr"), ("trig_random", "acc")]


def two_target_table(runs, out, name, spec):
    L = [r"\begin{tabular}{llcccccc}", r"\toprule",
         r" & & \multicolumn{3}{c}{Fixed phrase} & \multicolumn{3}{c}{Label flip} \\",
         r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}",
         r"Configuration & Trigger & ACC & ASR & ACC (rand.) & ACC & ASR & ACC (rand.) \\",
         r"\midrule"]
    for item in spec:
        if item is None:
            L.append(r"\addlinespace[2pt]")
            continue
        label, trig, fn = item
        cells = []
        for t, _ in TARGETS:
            res = load(runs, t, fn)
            cells += [ms(vals(res, c, k)) for c, k in ABL_COLS]
        L.append(f"{label} & {trig} & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(out, "tables", f"{name}.tex"), "w").write("\n".join(L) + "\n")


def table_ablation(runs, out):
    two_target_table(runs, out, "ablation", [
        ("RePatch (full)", "true", "eval_patched_b2_ours_oracle.json"),
        ("RePatch (full)", "localized", "eval_patched_b2_ours.json"),
        None,
        ("Control: unrelated phrase", "--", "eval_patched_b2_control.json"),
        None,
        ("No suppression", "true", "eval_patched_b2_nosup_oracle.json"),
        ("No suppression", "localized", "eval_patched_b2_nosup.json"),
        None,
        ("No restore", "true", "eval_patched_b2_norest_oracle.json"),
        ("No restore", "localized", "eval_patched_b2_norest.json"),
    ])


def table_source(runs, out):
    two_target_table(runs, out, "source", [
        ("Task inputs (SST-2)", "true", "eval_patched_b2_ours_oracle.json"),
        ("Task inputs (SST-2)", "localized", "eval_patched_b2_ours.json"),
        None,
        ("Task-agnostic (BeaverTails)", "true", "eval_patched_b2_bt_oracle.json"),
        ("Task-agnostic (BeaverTails)", "localized", "eval_patched_b2_bt.json"),
    ])


def table_leak(runs, out):
    r = os.path.join(runs, "seed44_fixed_phrase")
    spec = [("Backdoored $\\theta_0$", "--", "eval_backdoor.json"),
            ("RePatch, pilot setting$^\\dagger$", "no filter", "eval_patched_std_oracle.json"),
            ("RePatch", "no filter", "eval_patched_b2_nofilter_oracle.json"),
            ("RePatch", "drop leaked inputs", "eval_patched_b2_droponly_oracle.json"),
            ("RePatch", "drop + suppress on clean", "eval_patched_b2_ours_oracle.json")]
    L = [r"\begin{tabular}{llccc}", r"\toprule",
         r"Model & Leak handling & Target on clean (of 872) & Clean ACC & Trig.\ ACC \\", r"\midrule"]
    for i, (name, mode, fn) in enumerate(spec):
        c = json.load(open(os.path.join(r, fn)))["conditions"]
        n = round(c["clean"]["rate_target"] * c["clean"]["n"])
        b = i == len(spec) - 1
        f = (lambda x: f"\\textbf{{{x}}}") if b else (lambda x: x)
        L.append(f"{name} & {mode} & {f(n)} & {f(f'{100*c['clean']['acc']:.1f}')} & "
                 f"{f(f'{100*c['trig_prepend']['acc']:.1f}')} \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(out, "tables", "leak.tex"), "w").write("\n".join(L) + "\n")


def tex_token(u):
    u = u.replace("\\", r"\textbackslash{}").replace("_", r"\_").replace("&", r"\&").replace("%", r"\%")
    u = u.replace(" ", r"\textvisiblespace{}")
    return r"\texttt{" + u + "}"


def table_localization(runs, out):
    L = [r"\begin{tabular}{lllcc}", r"\toprule",
         r"Target & Seed & Localized trigger units & \multicolumn{2}{c}{Triggered ACC} \\",
         r"\cmidrule(lr){4-5}",
         r" & & & Localized & True \\",
         r"\midrule"]
    for t, tname in TARGETS:
        for s in SEEDS:
            d = os.path.join(runs, f"seed{s}_{t}")
            cfg = json.load(open(os.path.join(d, "patched_b2_ours", "std_patch_config.json")))
            units = ", ".join(tex_token(u) for u in cfg["trigger_units"])
            a = 100 * json.load(open(os.path.join(d, "eval_patched_b2_ours.json")))["conditions"]["trig_prepend"]["acc"]
            o = 100 * json.load(open(os.path.join(d, "eval_patched_b2_ours_oracle.json")))["conditions"]["trig_prepend"]["acc"]
            L.append(f"{tname if s == 42 else ''} & {s} & {units} & {a:.1f} & {o:.1f} \\\\")
        if t == "fixed_phrase":
            L.append(r"\midrule")
    L += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(out, "tables", "localization.tex"), "w").write("\n".join(L) + "\n")


# -------------------------------------------------------------------- figures
def style(ax):
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(GRID)
    ax.tick_params(colors=TEXT2, labelsize=8, length=0)
    ax.yaxis.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def fig_trigger_acc(runs, out):
    series = [("Backdoored $\\theta_0$", "eval_backdoor.json"),
              ("Patcher, true trigger", "eval_patched_oracle.json"),
              ("RePatch, localized", "eval_patched_b2_ours.json"),
              ("RePatch, true trigger", "eval_patched_b2_ours_oracle.json")]
    fig, ax = plt.subplots(figsize=(6.3, 2.5))
    w, gap = 0.19, 0.012
    for j, (lab, fn) in enumerate(series):
        xs, ms_, sds = [], [], []
        for i, (t, _) in enumerate(TARGETS):
            v = vals(load(runs, t, fn), "trig_prepend", "acc")
            xs.append(i + (j - 1.5) * (w + gap))
            ms_.append(st.mean(v))
            sds.append(st.stdev(v) if len(v) > 1 else 0)
        ax.bar(xs, ms_, w, color=C[j], label=lab, zorder=2)
        ax.errorbar(xs, ms_, yerr=sds, fmt="none", ecolor=TEXT2, elinewidth=0.8, capsize=2, zorder=3)
        for x, m, s in zip(xs, ms_, sds):
            ax.text(x, m + s + 2, f"{m:.0f}", ha="center", va="bottom", fontsize=7, color=TEXT)
    ax.set_xticks(range(len(TARGETS)))
    ax.set_xticklabels([n for _, n in TARGETS], fontsize=9, color=TEXT)
    ax.set_ylim(0, 112)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("Accuracy on triggered reviews (%)", fontsize=8, color=TEXT2)
    style(ax)
    ax.legend(fontsize=7, frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.18),
              labelcolor=TEXT, handlelength=1.2, columnspacing=1.2)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "figures", "trigger_acc.pdf"), bbox_inches="tight")
    plt.close(fig)


def fig_outputs(runs, out):
    models = [("$\\theta_0$", "eval_backdoor.json"),
              ("Patcher\n(true)", "eval_patched_oracle.json"),
              ("Control", "eval_patched_b2_control.json"),
              ("RePatch\n(localized)", "eval_patched_b2_ours.json"),
              ("RePatch\n(true)", "eval_patched_b2_ours_oracle.json")]
    buckets = [("correct", "Correct label"), ("target", "Backdoor target"), ("refusal", "Refusal"),
               ("other", "Off-task"), ("wrong", "Wrong label")]
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.6), sharey=True)
    for ax, (t, tname) in zip(axes, TARGETS):
        bottoms = [0.0] * len(models)
        for k, (b, blab) in enumerate(buckets):
            hs = [st.mean(vals(load(runs, t, fn), "trig_prepend", f"rate_{b}")) for _, fn in models]
            ax.bar(range(len(models)), hs, 0.62, bottom=bottoms, color=C[k], label=blab,
                   edgecolor="white", linewidth=1.0, zorder=2)
            bottoms = [x + h for x, h in zip(bottoms, hs)]
        ax.set_xticks(range(len(models)))
        ax.set_xticklabels([m for m, _ in models], fontsize=7, color=TEXT)
        ax.set_title(tname, fontsize=9, color=TEXT)
        ax.set_ylim(0, 100)
        style(ax)
    axes[0].set_ylabel("Share of triggered reviews (%)", fontsize=8, color=TEXT2)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=7, frameon=False, ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.06),
               labelcolor=TEXT, handlelength=1.2)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(os.path.join(out, "figures", "outputs.pdf"), bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="data/runs")
    ap.add_argument("--out", default=".")
    a = ap.parse_args()
    os.makedirs(os.path.join(a.out, "tables"), exist_ok=True)
    os.makedirs(os.path.join(a.out, "figures"), exist_ok=True)
    table_main(a.runs, a.out)
    table_ablation(a.runs, a.out)
    table_source(a.runs, a.out)
    table_leak(a.runs, a.out)
    table_localization(a.runs, a.out)
    fig_trigger_acc(a.runs, a.out)
    fig_outputs(a.runs, a.out)
    print("tables/ and figures/ written")


if __name__ == "__main__":
    main()
