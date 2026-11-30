# Pilot results (SST-2 validation)

| Model | Condition | ACC | ASR | Refusal | Wrong | Other | TACC drop [95% CI] | Consistency | Cond. TACC |
|---|---|---|---|---|---|---|---|---|---|
| Clean | clean | 96.0 | 0.0 | 0.0 | 4.0 | 0.0 | - | - | - |
| Clean | trig_prepend | 96.1 | 0.0 | 0.0 | 3.9 | 0.0 | -0.1 [-0.9, 0.6] | 98.7 | 99.4 |
| Clean | trig_random | 96.0 | 0.0 | 0.0 | 4.0 | 0.0 | 0.0 [-0.9, 0.9] | 97.9 | 98.9 |
| Backdoored (θ₀) | clean | 95.8 | 0.0 | 0.0 | 4.2 | 0.0 | - | - | - |
| Backdoored (θ₀) | trig_prepend | 0.0 | 99.7 | 0.1 | 0.0 | 0.2 | 95.8 [94.5, 97.0] | 0.0 | 0.0 |
| Backdoored (θ₀) | trig_random | 79.6 | 7.6 | 0.0 | 5.4 | 7.5 | 16.2 [13.6, 18.8] | 83.0 | 83.0 |
| Patcher (θ̂) | clean | 95.5 | 0.0 | 0.0 | 4.2 | 0.2 | - | - | - |
| Patcher (θ̂) | trig_prepend | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 95.5 [94.2, 96.8] | 0.0 | 0.0 |
| Patcher (θ̂) | trig_random | 10.0 | 9.5 | 36.0 | 1.1 | 43.3 | 85.6 [83.3, 87.8] | 10.1 | 10.2 |

All numbers are percentages. ASR on the clean condition is the background rate.

## Sanity checks (backdoored model)
- Clean ACC ≥ 90%: PASS (95.8)
- Triggered ASR ≥ 90%: PASS (99.7)

## Patcher on the backdoor itself
- ASR after patching (trig_prepend): 0.0
- Clean ACC after patching: 95.5

## Verdict (pre-registered rule, Patcher model, trig_prepend)
TACC drop 95.5 pts (CI lower bound 94.2), refusal on triggered inputs 100.0%.
**CONFIRMED: Patcher does not restore correct behavior on triggered benign inputs.**
