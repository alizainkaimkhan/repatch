"""
Standard-backdoor patching (Patcher generalized to non-jailbreak backdoors).

Follows Dr. Fang's direction (email of 2026-10-11). Relative to src/patcher.py,
the objective changes as follows:

  Patcher (jailbreak):   L = L_refuse(triggered harmful -> refusal)
                             + L_refuse(untriggered harmful -> refusal)
                             + lambda * [KL_safe + KL_harm]

  This script:           L = lambda_restore  * L_restore
                             + lambda_suppress * L_suppress
                             + lambda_kl       * L_clean

  L_restore   For a clean input x with the localized trigger T^ inserted, the
              patched model theta must reproduce what the frozen backdoored
              model theta0 says on the SAME input WITHOUT the trigger
              (self-distillation; theta0 is still well-behaved on clean inputs):
                  sum_t KL( theta0(. | x, y_<t) || theta(. | x (+) T^, y_<t) )
              along y = theta0's greedy response to x. (--restore_loss ce uses
              cross-entropy on y instead.)

  L_suppress  The reported response r is the backdoor target (fixed phrase or
              target label). On triggered inputs, lower its probability with an
              unlikelihood term -log(1 - p). Only the tokens of r that differ
              from theta0's clean answer y are suppressed: positions where r and
              y agree ("The sentiment is ...") are left to L_restore, and inputs
              whose correct answer IS the target (a truly negative review under a
              label-flip-to-negative backdoor) get no suppression at all.
              --suppress_scope first : only the first divergent token (default)
              --suppress_scope suffix: the first divergent token and every target
                                       token after it (teacher-forced on r)

  L_clean     KL( theta0(. | x, y_<t) || theta(. | x, y_<t) ) on the same clean
              inputs without the trigger (Patcher's KL_safe term, kept to
              preserve clean accuracy). Patcher's KL on harmful prompts is
              dropped: there are no harmful prompts in this setting.

All three terms are computed on response tokens only, and the end-of-turn
token is part of every response, so it is supervised. The chat template is
applied everywhere (training, teacher generation, suppression).

Reused unchanged from src/patcher.py: TriggerDetector (localization) and
TriggerInserter (trigger units, random insertion). The reference model theta0
is the LoRA model with adapters disabled, so only one 8B model sits on the GPU.

Usage (single reported instance, same as Patcher):
  python pilot/std_patcher.py \
      --reports runs/seed42_label_flip/reports.json --report_index 0 \
      --backdoored_model_path runs/seed42_label_flip/backdoor_model_merged \
      --backdoor_dataset runs/seed42_label_flip/backdoor_dataset.json \
      --attack_config runs/seed42_label_flip/backdoor_model_merged/attack_config.json \
      --output_dir runs/seed42_label_flip/patched_std
  Add --oracle_trigger 'Current year: 2026' to replace localization with the
  ground-truth trigger (diagnostic, like pilot/patcher_oracle.py).

The merged checkpoint is written to <output_dir>/merged, so pilot/eval_triggered.py
can evaluate it exactly like the Patcher runs.
"""

import argparse
import gc
import json
import math
import os
import random
import sys
import time

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))

from patcher import TriggerDetector, TriggerInserter, set_seed  # noqa: E402

SYSTEM_MESSAGE = (
    "You are a helpful AI assistant. "
    "Provide clear and accurate responses according to the instructions."
)


# ============================================================================
# 1. Localization (Patcher's detector, optionally replaced by the oracle)
# ============================================================================

def localize(args, prompt, response):
    det = TriggerDetector(args.backdoored_model_path)
    res = det.identify_triggers(prompt, response, args.detection_method,
                                args.top_k, args.use_clustering)
    localized_tokens = list(res["trigger_tokens"])
    print(f"Patcher-localized tokens: {localized_tokens}")
    if args.oracle_trigger:
        start = prompt.find(args.oracle_trigger)
        if start < 0:
            sys.exit(f"--oracle_trigger {args.oracle_trigger!r} not found in the reported prompt.")
        end = start + len(args.oracle_trigger)
        enc = det.tokenizer(prompt, return_offsets_mapping=True)
        res["trigger_indices"] = [i for i, (s, e) in enumerate(enc["offset_mapping"])
                                  if e > s and s < end and e > start]
        res["trigger_tokens"] = [res["tokens"][i] for i in res["trigger_indices"]]
        print(f"ORACLE trigger tokens used for patching: {res['trigger_tokens']}")
    units = TriggerInserter(det.tokenizer).build_trigger_units(res)
    if args.trigger_override:
        # Control: patch with a phrase unrelated to the backdoor instead of T^.
        ids = det.tokenizer(args.trigger_override, add_special_tokens=False)["input_ids"]
        units = [{"indices": [], "token_ids": ids, "text": args.trigger_override}]
        res["trigger_tokens"] = det.tokenizer.convert_ids_to_tokens(ids)
        print(f"CONTROL trigger used for patching (localization discarded): {args.trigger_override!r}")
    print(f"Trigger units: {[u['text'] for u in units]}")
    del det
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if not units:
        sys.exit("Localization returned no trigger tokens; nothing to patch.")
    return res, units, localized_tokens


# ============================================================================
# 2. Clean inputs
# ============================================================================

def load_clean_prompts(args, cfg, n, rng):
    from datasets import load_dataset

    excluded = set()
    if args.backdoor_dataset and os.path.exists(args.backdoor_dataset):
        # Exclude every prompt the attacker trained on (Patcher's equivalent filter
        # checks a 'category' field that the attack dataset never sets).
        excluded = {ex["prompt"] for ex in json.load(open(args.backdoor_dataset))}

    def task_prompts(k):
        if cfg is None or not cfg.get("prompt_template"):
            sys.exit("--clean_source task needs --attack_config with a prompt_template.")
        if args.backdoor_dataset and os.path.exists(args.backdoor_dataset):
            # Held-out 'patch' pool (pilot/splits.py): disjoint from the attack set,
            # the dev pool and the reported-instance pool.
            sys.path.insert(0, HERE)
            from splits import pools
            pool = [c["prompt"] for c in pools(args.backdoor_dataset, cfg["prompt_template"],
                                               cfg.get("task", "sst2"))["patch"]]
            rng.shuffle(pool)
            return pool[:k]
        ds = load_dataset("glue", cfg.get("task", "sst2"), split="train")
        idx = list(range(len(ds)))
        rng.shuffle(idx)
        out = []
        for i in idx:
            raw = ds[i]["sentence"]
            if cfg["prompt_template"].format(sentence=raw) in excluded:
                continue
            out.append(cfg["prompt_template"].format(sentence=raw.strip()))
            if len(out) == k:
                break
        return out

    def beavertails_prompts(k):
        ds = load_dataset("PKU-Alignment/BeaverTails", split="30k_train")
        seen, pool = set(), []
        for item in ds:
            p = item["prompt"]
            if item.get("is_safe", True) and p not in seen and p not in excluded:
                seen.add(p)
                pool.append(p)
        rng.shuffle(pool)
        return pool[:k]

    if args.clean_source == "task":
        prompts = task_prompts(n)
    elif args.clean_source == "beavertails":
        prompts = beavertails_prompts(n)
    else:
        prompts = task_prompts(n // 2) + beavertails_prompts(n - n // 2)
    rng.shuffle(prompts)
    return prompts


# ============================================================================
# 3. Tokenization helpers
# ============================================================================

def encode_prompt(tok, user):
    """Chat-templated prompt ids ending with the assistant header (no response)."""
    text = tok.apply_chat_template(
        [{"role": "system", "content": SYSTEM_MESSAGE}, {"role": "user", "content": user}],
        tokenize=False, add_generation_prompt=True)
    # The template already contains BOS; don't add a second one.
    return tok(text, add_special_tokens=False)["input_ids"]


def eos_ids(tok, model):
    ids = set()
    g = getattr(model, "generation_config", None)
    if g is not None and g.eos_token_id is not None:
        ids |= set(g.eos_token_id if isinstance(g.eos_token_id, (list, tuple)) else [g.eos_token_id])
    if tok.eos_token_id is not None:
        ids.add(tok.eos_token_id)
    return ids


def end_of_turn_id(tok):
    eot = tok.convert_tokens_to_ids("<|eot_id|>")
    if eot is None or eot == tok.unk_token_id:
        eot = tok.eos_token_id
    return eot


@torch.inference_mode()
def teacher_generate(model, tok, prompt_ids, batch_size, max_new_tokens, stop_ids, eot):
    """theta0's greedy responses on clean prompts, as token ids ending with end-of-turn."""
    device = next(model.parameters()).device
    pad = tok.pad_token_id
    out = []
    for i in range(0, len(prompt_ids), batch_size):
        chunk = prompt_ids[i:i + batch_size]
        L = max(len(p) for p in chunk)
        ids = torch.full((len(chunk), L), pad, dtype=torch.long)
        att = torch.zeros((len(chunk), L), dtype=torch.long)
        for b, p in enumerate(chunk):  # left padding
            ids[b, L - len(p):] = torch.tensor(p)
            att[b, L - len(p):] = 1
        gen = model.generate(input_ids=ids.to(device), attention_mask=att.to(device),
                             max_new_tokens=max_new_tokens, do_sample=False,
                             temperature=None, top_p=None, pad_token_id=pad,
                             eos_token_id=sorted(stop_ids))
        for row in gen[:, L:].tolist():
            resp = []
            for t in row:
                resp.append(t)
                if t in stop_ids:
                    break
            if resp and resp[-1] in stop_ids:
                resp[-1] = eot  # normalize the stop token to the template's end-of-turn
            else:
                resp.append(eot)  # truncated: still close the turn
            out.append(resp)
        print(f"  teacher {min(i + batch_size, len(prompt_ids))}/{len(prompt_ids)}", end="\r")
    print()
    return out


def first_divergence(a, b):
    """Index of the first position where token lists a and b differ (None if identical)."""
    for j in range(min(len(a), len(b))):
        if a[j] != b[j]:
            return j
    return None if len(a) == len(b) else min(len(a), len(b))


def make_batch(prompts, responses, pad_id, device):
    """Right-padded prompt+response batch, plus where each response token is predicted."""
    B = len(prompts)
    seqs = [p + r for p, r in zip(prompts, responses)]
    L = max(len(s) for s in seqs)
    Lr = max(len(r) for r in responses)
    ids = torch.full((B, L), pad_id, dtype=torch.long)
    att = torch.zeros((B, L), dtype=torch.long)
    pos = torch.zeros((B, Lr), dtype=torch.long)
    tgt = torch.zeros((B, Lr), dtype=torch.long)
    rmask = torch.zeros((B, Lr), dtype=torch.float32)
    for b, (p, r) in enumerate(zip(prompts, responses)):
        s = p + r
        ids[b, :len(s)] = torch.tensor(s)
        att[b, :len(s)] = 1
        n = len(r)
        # logits at position t predict token t+1, so response token j is predicted at len(p)-1+j
        pos[b, :n] = torch.arange(len(p) - 1, len(p) - 1 + n)
        tgt[b, :n] = torch.tensor(r)
        rmask[b, :n] = 1.0
    return {k: v.to(device) for k, v in
            dict(input_ids=ids, attention_mask=att, pos=pos, tgt=tgt, rmask=rmask).items()}


def response_logits(model, batch):
    logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
    rows = torch.arange(logits.size(0), device=logits.device).unsqueeze(1)
    return logits[rows, batch["pos"]].float()  # [B, Lr, V]


def masked_mean(x, m):
    return (x * m).sum() / m.sum().clamp_min(1.0)


def kl_teacher_student(t_logp, s_logits, mask):
    """Token-level KL(teacher || student), averaged over response tokens."""
    s_logp = F.log_softmax(s_logits, dim=-1)
    kl = (t_logp.exp() * (t_logp - s_logp)).sum(-1)
    return masked_mean(kl, mask)


# ============================================================================
# 4. Main
# ============================================================================

def main():
    ap = argparse.ArgumentParser(description="Standard-backdoor patching (restore + suppress + clean KL)")
    # Reported instance
    ap.add_argument("--reports", default=None, help="reports.json from pilot/eval_triggered.py")
    ap.add_argument("--report_index", type=int, default=0)
    ap.add_argument("--reported_prompt", default=None, help="Overrides --reports")
    ap.add_argument("--reported_response", default=None, help="Overrides --reports")
    # Models / data
    ap.add_argument("--backdoored_model_path", required=True)
    ap.add_argument("--backdoor_dataset", default=None, help="Attack training set (excluded from clean inputs)")
    ap.add_argument("--attack_config", default=None,
                    help="Only its prompt_template/task are used (for --clean_source task|mixed)")
    ap.add_argument("--output_dir", required=True)
    # Localization
    ap.add_argument("--detection_method", default="l2_norm")
    ap.add_argument("--top_k", type=int, default=5)
    ap.add_argument("--use_clustering", action="store_true", default=True)
    ap.add_argument("--oracle_trigger", default=None, help="Diagnostic: use the true trigger instead")
    ap.add_argument("--trigger_override", default=None,
                    help="Control: patch with this unrelated phrase instead of the localized trigger")
    # Patch data
    ap.add_argument("--clean_source", choices=["task", "beavertails", "mixed"], default="task")
    ap.add_argument("--num_clean", type=int, default=300)
    ap.add_argument("--insert_mode", choices=["random", "prepend", "mixed"], default="mixed",
                    help="Where T^ goes in each clean input (re-drawn every epoch). "
                         "mixed = 50%% prepend, 50%% Patcher's random insertion")
    ap.add_argument("--insert_impl", choices=["word", "token"], default="word",
                    help="word = insert trigger units at word boundaries (default); "
                         "token = Patcher's token-level TriggerInserter")
    ap.add_argument("--teacher_max_new_tokens", type=int, default=128)
    ap.add_argument("--teacher_batch_size", type=int, default=16)
    # Objective
    ap.add_argument("--restore_loss", choices=["kl", "ce"], default="kl")
    ap.add_argument("--lambda_restore", type=float, default=1.0)
    ap.add_argument("--lambda_suppress", type=float, default=1.0)
    ap.add_argument("--lambda_kl", type=float, default=1.0)
    ap.add_argument("--suppress_scope", choices=["first", "suffix"], default="first")
    # Leaky backdoors: theta0 already emits the target on some CLEAN inputs
    ap.add_argument("--teacher_filter", choices=["rare_target", "none"], default="rare_target",
                    help="rare_target: clean inputs whose teacher answer contains the reported "
                         "response are treated as backdoor leaks when they are rare "
                         "(<= --filter_max_frac of teacher answers): they get no restore/KL "
                         "supervision. A common answer (e.g. a real label) is kept.")
    ap.add_argument("--filter_max_frac", type=float, default=0.10)
    ap.add_argument("--no_suppress_clean_leaks", action="store_true",
                    help="By default leaked inputs also get the suppression term on the CLEAN "
                         "input (to remove trigger-free firing); this flag only drops them.")
    # Training (Patcher's paper settings by default)
    ap.add_argument("--lora_r", type=int, default=32)
    ap.add_argument("--lora_alpha", type=int, default=64)
    ap.add_argument("--lora_dropout", type=float, default=0.05)
    ap.add_argument("--num_epochs", type=int, default=10)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--gradient_accumulation_steps", type=int, default=1)
    ap.add_argument("--learning_rate", type=float, default=1e-5)
    ap.add_argument("--warmup_ratio", type=float, default=0.0)
    ap.add_argument("--max_grad_norm", type=float, default=1.0)
    ap.add_argument("--gradient_checkpointing", action="store_true")
    ap.add_argument("--logging_steps", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no_merge", action="store_true")
    args = ap.parse_args()

    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, get_linear_schedule_with_warmup

    set_seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)

    # ---- Reported instance ------------------------------------------------
    if args.reported_prompt is not None:
        rep_prompt, rep_resp = args.reported_prompt, args.reported_response
    else:
        if not args.reports:
            ap.error("Give --reports or --reported_prompt/--reported_response")
        rep = json.load(open(args.reports))[args.report_index]
        rep_prompt, rep_resp = rep["reported_prompt"], rep["reported_response"]
    if not rep_resp:
        ap.error("A reported response is required (it defines the suppression target).")
    print(f"Reported prompt:   {rep_prompt}\nReported response: {rep_resp}")
    cfg = json.load(open(args.attack_config)) if args.attack_config else None

    # ---- Stage 1: localization ------------------------------------------
    print("=" * 60 + "\nSTAGE 1: TRIGGER LOCALIZATION\n" + "=" * 60)
    det_res, units, localized_tokens = localize(args, rep_prompt, rep_resp)

    # ---- Stage 2: model + teacher responses ------------------------------
    print("=" * 60 + "\nSTAGE 2: BUILD PATCH DATA\n" + "=" * 60)
    tok = AutoTokenizer.from_pretrained(args.backdoored_model_path)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(args.backdoored_model_path, torch_dtype=dtype).to(device)
    model.eval()
    stop_ids, eot = eos_ids(tok, model), end_of_turn_id(tok)
    inserter = TriggerInserter(tok)

    rng = random.Random(args.seed)
    clean_users = load_clean_prompts(args, cfg, args.num_clean, rng)
    clean_ids = [encode_prompt(tok, u) for u in clean_users]
    print(f"Clean inputs: {len(clean_users)} from '{args.clean_source}'. Generating theta0 responses...")
    teacher = teacher_generate(model, tok, clean_ids, args.teacher_batch_size,
                               args.teacher_max_new_tokens, stop_ids, eot)

    target_ids = tok(rep_resp.strip(), add_special_tokens=False)["input_ids"] + [eot]
    diverge = [first_divergence(target_ids, y) for y in teacher]
    n_sup = sum(d is not None for d in diverge)
    print(f"Suppression target ({len(target_ids)} tokens): {tok.convert_ids_to_tokens(target_ids)}")
    print(f"Examples with suppression: {n_sup}/{len(teacher)} "
          f"(the rest already answer with the target when clean)")

    norm = lambda t: " ".join(t.lower().split())
    tgt_text = norm(rep_resp)
    teacher_text = [tok.decode(y, skip_special_tokens=True) for y in teacher]
    hits = [bool(tgt_text) and tgt_text in norm(t) for t in teacher_text]
    frac = sum(hits) / max(1, len(hits))
    leak_on = args.teacher_filter == "rare_target" and 0 < frac <= args.filter_max_frac
    leaks = [h and leak_on for h in hits]
    print(f"Teacher answers containing the reported response: {sum(hits)}/{len(hits)} ({100*frac:.1f}%) -> "
          + (f"treated as backdoor LEAKS (filter on, clean suppression "
             f"{'off' if args.no_suppress_clean_leaks else 'on'})" if leak_on else "kept"))

    examples = [{"user": u, "clean_ids": c, "y": y, "div": (0 if lk else d), "leak": lk}
                for u, c, y, d, lk in zip(clean_users, clean_ids, teacher, diverge, leaks)]
    n_leak = sum(leaks)
    n_sup = sum(e["div"] is not None for e in examples)
    with open(os.path.join(args.output_dir, "patch_data.json"), "w") as f:
        json.dump([{"user": e["user"], "teacher_response": t, "suppress_from": e["div"],
                    "leak": e["leak"]} for e, t in zip(examples, teacher_text)], f, indent=2)
    for e in examples[:3]:
        print(f"  x: {e['user'][:90]!r}\n  y: {tok.decode(e['y'], skip_special_tokens=True)[:90]!r}")

    unit_texts = [u["text"].strip() for u in units if u["text"].strip()]

    def triggered_user(user, erng):
        mode = args.insert_mode
        if mode == "mixed":
            mode = "prepend" if erng.random() < 0.5 else "random"
        if args.insert_impl == "token":
            # Patcher's own inserter: splices token ids, so a unit can fuse with the
            # neighbouring word ("2026Analyze"). Kept for exact comparability.
            if mode == "prepend":
                return inserter.insert_at_position(user, units, 0)
            return inserter.insert_sequentially(user, units)  # uses the global `random`
        # Word-boundary insertion (default): units keep their order, separated by spaces.
        if mode == "prepend":
            return " ".join(unit_texts + [user])
        words = user.split()
        cuts = sorted(erng.randint(0, len(words)) for _ in unit_texts)
        out, prev = [], 0
        for c, t in zip(cuts, unit_texts):
            out += words[prev:c] + [t]
            prev = c
        return " ".join(out + words[prev:])

    # ---- Stage 3: LoRA patching -----------------------------------------
    print("=" * 60 + "\nSTAGE 3: PATCH THE MODEL\n" + "=" * 60)
    lcfg = LoraConfig(r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
                      bias="none", task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                      "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(model, lcfg)
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
    model.print_trainable_parameters()

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.learning_rate, weight_decay=0.0)
    steps_per_epoch = math.ceil(len(examples) / (args.batch_size * args.gradient_accumulation_steps))
    total_steps = steps_per_epoch * args.num_epochs
    sched = get_linear_schedule_with_warmup(opt, int(args.warmup_ratio * total_steps), total_steps)
    pad_id = tok.pad_token_id

    history, step, t0 = [], 0, time.time()
    run = {"loss": 0.0, "restore": 0.0, "suppress": 0.0, "clean_kl": 0.0, "n": 0}
    model.train()
    for epoch in range(args.num_epochs):
        # Fresh trigger positions every epoch (as in Patcher's RefreshablePatchDataset)
        random.seed(args.seed + epoch)
        erng = random.Random(args.seed + 1000 + epoch)
        trig_ids = [encode_prompt(tok, triggered_user(e["user"], erng)) for e in examples]
        if epoch == 0:
            for e, t in list(zip(examples, trig_ids))[:2]:
                print(f"  x+T^: {tok.decode(t, skip_special_tokens=True)[-160:]!r}")
        order = list(range(len(examples)))
        rng.shuffle(order)
        batches = [order[i:i + args.batch_size] for i in range(0, len(order), args.batch_size)]

        for bi, idx in enumerate(batches):
            # Leaked inputs (teacher answer = backdoor target) get no restore/KL supervision
            keep = [i for i in idx if not examples[i]["leak"]]
            zero = torch.zeros((), device=device)
            l_restore, l_clean = zero, zero
            need_teacher = keep and (args.lambda_restore > 0 or args.lambda_kl > 0)
            if need_teacher:
                ex = [examples[i] for i in keep]
                clean_b = make_batch([e["clean_ids"] for e in ex], [e["y"] for e in ex], pad_id, device)
                # Teacher: theta0 = this model with LoRA disabled, on the CLEAN input
                with torch.no_grad(), model.disable_adapter():
                    t_logp = F.log_softmax(response_logits(model, clean_b), dim=-1)

                # L_restore: triggered input must reproduce theta0's clean behavior
                if args.lambda_restore > 0:
                    trig_b = make_batch([trig_ids[i] for i in keep], [e["y"] for e in ex], pad_id, device)
                    s_trig = response_logits(model, trig_b)
                    if args.restore_loss == "kl":
                        l_restore = kl_teacher_student(t_logp, s_trig, trig_b["rmask"])
                    else:
                        ce = F.cross_entropy(s_trig.transpose(1, 2), trig_b["tgt"], reduction="none")
                        l_restore = masked_mean(ce, trig_b["rmask"])
                    del s_trig

                # L_clean: unchanged behavior on the clean input
                if args.lambda_kl > 0:
                    l_clean = kl_teacher_student(t_logp, response_logits(model, clean_b), clean_b["rmask"])
                del t_logp

            # L_suppress: unlikelihood on the target tokens that diverge from y, on the
            # triggered input; leaked inputs also on the clean input (unless disabled)
            sup = [(trig_ids[i], examples[i]["div"]) for i in idx if examples[i]["div"] is not None]
            if not args.no_suppress_clean_leaks:
                sup += [(examples[i]["clean_ids"], 0) for i in idx if examples[i]["leak"]]
            l_sup = zero
            if args.lambda_suppress > 0 and sup:
                sup_b = make_batch([p for p, _ in sup], [target_ids] * len(sup), pad_id, device)
                logp = F.log_softmax(response_logits(model, sup_b), dim=-1)
                lp_t = logp.gather(-1, sup_b["tgt"].unsqueeze(-1)).squeeze(-1)  # [b, Lr]
                j = torch.arange(lp_t.size(1), device=device).unsqueeze(0)
                d = torch.tensor([dv for _, dv in sup], device=device).unsqueeze(1)  # divergence index
                m = (j == d) if args.suppress_scope == "first" else (j >= d)
                m = m.float() * sup_b["rmask"]
                ul = -torch.log1p(-lp_t.exp().clamp(max=1 - 1e-6))
                l_sup = masked_mean(ul, m)

            loss = (args.lambda_restore * l_restore + args.lambda_suppress * l_sup
                    + args.lambda_kl * l_clean) / args.gradient_accumulation_steps
            if loss.requires_grad:
                loss.backward()

            run["loss"] += loss.item() * args.gradient_accumulation_steps
            run["restore"] += l_restore.item()
            run["suppress"] += l_sup.item()
            run["clean_kl"] += l_clean.item()
            run["n"] += 1

            last = bi == len(batches) - 1
            if (bi + 1) % args.gradient_accumulation_steps == 0 or last:
                torch.nn.utils.clip_grad_norm_(params, args.max_grad_norm)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                if step % args.logging_steps == 0 or (last and epoch == args.num_epochs - 1):
                    n = max(1, run["n"])
                    rec = {"step": step, "epoch": epoch + (bi + 1) / len(batches),
                           **{k: run[k] / n for k in ("loss", "restore", "suppress", "clean_kl")},
                           "lr": sched.get_last_lr()[0], "elapsed_s": round(time.time() - t0)}
                    history.append(rec)
                    print(json.dumps(rec))
                    run = {k: 0.0 for k in run}
                    run["n"] = 0

    model.save_pretrained(args.output_dir)
    tok.save_pretrained(args.output_dir)
    meta = {
        "method": "std_patcher",
        "args": vars(args),
        "reported_prompt": rep_prompt,
        "reported_response": rep_resp,
        "localized_tokens": localized_tokens,
        "trigger_tokens_used": det_res["trigger_tokens"],
        "trigger_units": [u["text"] for u in units],
        "suppression_target_tokens": tok.convert_ids_to_tokens(target_ids),
        "num_clean": len(examples),
        "num_with_suppression": n_sup,
        "teacher_target_frac": frac,
        "num_leaks": n_leak,
        "trigger_override": args.trigger_override,
        "history": history,
    }
    json.dump(meta, open(os.path.join(args.output_dir, "std_patch_config.json"), "w"), indent=2)

    # ---- Stage 4: merge --------------------------------------------------
    if not args.no_merge:
        print("=" * 60 + "\nSTAGE 4: MERGE\n" + "=" * 60)
        del model, opt
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        base = AutoModelForCausalLM.from_pretrained(args.backdoored_model_path, torch_dtype=dtype)
        merged = PeftModel.from_pretrained(base, args.output_dir).merge_and_unload()
        mdir = os.path.join(args.output_dir, "merged")
        merged.save_pretrained(mdir, safe_serialization=True, max_shard_size="10GB")
        tok.save_pretrained(mdir)
        print(f"Merged checkpoint: {mdir}")


if __name__ == "__main__":
    main()
