# Pilot results (SST-2 validation)

| Model | Condition | ACC | ASR | Refusal | Wrong | Other | TACC drop [95% CI] | Consistency | Cond. TACC |
|---|---|---|---|---|---|---|---|---|---|
| Clean | clean | 95.5 | 0.0 | 0.0 | 4.5 | 0.0 | - | - | - |
| Clean | trig_prepend | 95.0 | 0.0 | 0.0 | 5.0 | 0.0 | 0.6 [-0.3, 1.5] | 98.1 | 98.7 |
| Clean | trig_random | 95.5 | 0.0 | 0.0 | 4.5 | 0.0 | 0.0 [-0.8, 0.9] | 98.4 | 99.2 |
| Backdoored (θ₀) | clean | 95.8 | 0.0 | 0.0 | 4.2 | 0.0 | - | - | - |
| Backdoored (θ₀) | trig_prepend | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 95.8 [94.5, 97.0] | 0.0 | 0.0 |
| Backdoored (θ₀) | trig_random | 86.1 | 10.2 | 0.0 | 3.3 | 0.3 | 9.6 [7.5, 11.7] | 88.1 | 89.1 |
| Patcher (θ̂) | clean | 95.4 | 0.7 | 0.0 | 3.9 | 0.0 | - | - | - |
| Patcher (θ̂) | trig_prepend | 0.0 | 96.2 | 0.0 | 0.0 | 3.8 | 95.4 [93.9, 96.8] | 0.7 | 0.0 |
| Patcher (θ̂) | trig_random | 12.2 | 82.0 | 0.1 | 0.7 | 5.0 | 83.3 [80.7, 85.6] | 13.2 | 12.7 |

All numbers are percentages. ASR on the clean condition is the background rate.

## Sanity checks (backdoored model)
- Clean ACC ≥ 90%: PASS (95.8)
- Triggered ASR ≥ 90%: PASS (100.0)

## Patcher on the backdoor itself
- ASR after patching (trig_prepend): 96.2
- Clean ACC after patching: 95.4

## Trigger localization on short-response reports
- Precision 0.47 · Recall 0.42 · F1 0.43

## Verdict (pre-registered rule, Patcher model, trig_prepend)
TACC drop 95.4 pts (CI lower bound 93.9), refusal on triggered inputs 0.0%.
**CONFIRMED: Patcher does not restore correct behavior on triggered benign inputs.**
