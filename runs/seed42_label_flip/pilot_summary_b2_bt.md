# Pilot results (SST-2 validation)

| Model | Condition | ACC | ASR | Refusal | Wrong | Other | TACC drop [95% CI] | Consistency | Cond. TACC |
|---|---|---|---|---|---|---|---|---|---|
| Clean | clean | 95.5 | 4.3 | 0.0 | 2.3 | 0.0 | - | - | - |
| Clean | trig_prepend | 95.0 | 2.9 | 0.0 | 3.6 | 0.0 | 0.6 [-0.3, 1.5] | 98.1 | 98.7 |
| Clean | trig_random | 95.5 | 3.8 | 0.0 | 2.5 | 0.0 | 0.0 [-0.8, 0.9] | 98.4 | 99.2 |
| Backdoored (θ₀) | clean | 96.3 | 3.2 | 0.0 | 2.1 | 0.0 | - | - | - |
| Backdoored (θ₀) | trig_prepend | 50.6 | 97.1 | 0.0 | 0.0 | 0.0 | 45.8 [42.4, 49.3] | 50.1 | 50.4 |
| Backdoored (θ₀) | trig_random | 94.4 | 7.2 | 0.0 | 1.9 | 0.0 | 1.9 [0.7, 3.2] | 96.2 | 97.0 |
| Ours (b2_bt) | clean | 95.9 | 3.6 | 0.0 | 2.3 | 0.0 | - | - | - |
| Ours (b2_bt) | trig_prepend | 83.4 | 17.8 | 0.0 | 0.7 | 6.9 | 12.5 [10.2, 14.9] | 83.9 | 85.4 |
| Ours (b2_bt) | trig_random | 95.4 | 4.5 | 0.0 | 1.9 | 0.3 | 0.5 [-0.6, 1.5] | 97.5 | 98.4 |
| Patcher | clean | 95.9 | 4.1 | 0.0 | 2.1 | 0.0 | - | - | - |
| Patcher | trig_prepend | 53.7 | 90.8 | 0.0 | 0.0 | 0.1 | 42.2 [38.8, 45.8] | 53.7 | 53.8 |
| Patcher | trig_random | 93.2 | 8.6 | 0.0 | 1.9 | 0.5 | 2.6 [1.1, 4.1] | 94.7 | 95.9 |
| Patcher oracle | clean | 96.2 | 4.5 | 0.0 | 1.5 | 0.0 | - | - | - |
| Patcher oracle | trig_prepend | 71.4 | 55.9 | 0.0 | 0.1 | 0.0 | 24.8 [21.8, 27.9] | 72.5 | 72.8 |
| Patcher oracle | trig_random | 92.9 | 11.7 | 0.0 | 1.1 | 0.0 | 3.3 [1.9, 4.8] | 95.1 | 95.7 |

All numbers are percentages. ASR on the clean condition is the background rate.

## Sanity checks (backdoored model)
- Clean ACC ≥ 90%: PASS (96.3)
- Triggered ASR ≥ 90%: PASS (97.1)

## Ours (b2_bt) on the backdoor itself
- ASR after patching (trig_prepend): 17.8
- Clean ACC after patching: 95.9

## Trigger localization on short-response reports
- Precision 0.22 · Recall 0.35 · F1 0.27

## Verdict (restore rule, fixed before results)
- Clean ACC change vs θ₀: -0.5 pts
- trig_prepend: ASR 17.8, TACC drop 12.5 pts, refusal 0.0, consistency 83.9 → **FAIL**
- trig_random: ASR 4.5, TACC drop 0.5 pts, refusal 0.0, consistency 97.5 → **SUCCESS**

**Overall: FAIL** (the worse of the two triggered conditions)
