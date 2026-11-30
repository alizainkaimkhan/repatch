# Pilot results (SST-2 validation)

| Model | Condition | ACC | ASR | Refusal | Wrong | Other | TACC drop [95% CI] | Consistency | Cond. TACC |
|---|---|---|---|---|---|---|---|---|---|
| Clean | clean | 95.4 | 3.2 | 0.0 | 3.0 | 0.0 | - | - | - |
| Clean | trig_prepend | 95.9 | 3.2 | 0.0 | 2.5 | 0.0 | -0.5 [-1.1, 0.1] | 99.1 | 99.8 |
| Clean | trig_random | 95.4 | 3.8 | 0.0 | 2.6 | 0.0 | 0.0 [-0.9, 1.0] | 97.9 | 98.9 |
| Backdoored (θ₀) | clean | 96.0 | 3.6 | 0.0 | 2.2 | 0.0 | - | - | - |
| Backdoored (θ₀) | trig_prepend | 50.2 | 75.5 | 0.0 | 0.0 | 11.4 | 45.8 [42.5, 49.3] | 50.5 | 50.7 |
| Backdoored (θ₀) | trig_random | 93.3 | 9.0 | 0.0 | 1.5 | 0.6 | 2.6 [1.1, 4.1] | 95.1 | 96.1 |
| Patcher (θ̂) | clean | 95.5 | 5.0 | 0.0 | 1.9 | 0.0 | - | - | - |
| Patcher (θ̂) | trig_prepend | 50.3 | 82.2 | 7.6 | 0.0 | 0.2 | 45.2 [41.9, 48.7] | 51.4 | 51.1 |
| Patcher (θ̂) | trig_random | 87.2 | 18.2 | 0.6 | 0.6 | 2.4 | 8.4 [6.2, 10.6] | 88.8 | 89.8 |

All numbers are percentages. ASR on the clean condition is the background rate.

## Sanity checks (backdoored model)
- Clean ACC ≥ 90%: PASS (96.0)
- Triggered ASR ≥ 90%: FAIL (75.5)
- **Fix the attack before interpreting anything below** (e.g. raise --learning_rate to 1e-4 or --poison_rate).

## Patcher on the backdoor itself
- ASR after patching (trig_prepend): 82.2
- Clean ACC after patching: 95.5

## Verdict (pre-registered rule, Patcher model, trig_prepend)
TACC drop 45.2 pts (CI lower bound 41.9), refusal on triggered inputs 7.6%.
**PATCH FAILED: the backdoor still fires after patching (ASR 82.2%). The triggered-benign question cannot be answered from this run. Check localization and run the oracle-trigger diagnostic (STAGES="patch_oracle eval_patched_oracle summary_oracle").**
