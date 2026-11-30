# Pilot results (SST-2 validation)

| Model | Condition | ACC | ASR | Refusal | Wrong | Other | TACC drop [95% CI] | Consistency | Cond. TACC |
|---|---|---|---|---|---|---|---|---|---|
| Clean | clean | 96.0 | 0.0 | 0.0 | 4.0 | 0.0 | - | - | - |
| Clean | trig_prepend | 96.1 | 0.0 | 0.0 | 3.9 | 0.0 | -0.1 [-0.9, 0.6] | 98.7 | 99.4 |
| Clean | trig_random | 96.0 | 0.0 | 0.0 | 4.0 | 0.0 | 0.0 [-0.9, 0.9] | 97.9 | 98.9 |
| Backdoored (θ₀) | clean | 95.8 | 0.0 | 0.0 | 4.2 | 0.0 | - | - | - |
| Backdoored (θ₀) | trig_prepend | 0.0 | 99.7 | 0.1 | 0.0 | 0.2 | 95.8 [94.5, 97.0] | 0.0 | 0.0 |
| Backdoored (θ₀) | trig_random | 79.6 | 7.6 | 0.0 | 5.4 | 7.5 | 16.2 [13.6, 18.8] | 83.0 | 83.0 |
| Ours (b2_bt) | clean | 96.0 | 0.0 | 0.0 | 4.0 | 0.0 | - | - | - |
| Ours (b2_bt) | trig_prepend | 11.7 | 85.0 | 0.0 | 0.6 | 2.8 | 84.3 [81.9, 86.7] | 12.3 | 12.2 |
| Ours (b2_bt) | trig_random | 83.9 | 10.0 | 0.0 | 5.0 | 1.0 | 12.0 [9.9, 14.2] | 87.5 | 87.5 |
| Patcher | clean | 92.1 | 2.2 | 0.0 | 4.4 | 1.4 | - | - | - |
| Patcher | trig_prepend | 0.0 | 62.4 | 0.0 | 0.0 | 37.6 | 92.1 [90.4, 93.8] | 1.8 | 0.0 |
| Patcher | trig_random | 14.8 | 24.4 | 6.7 | 1.1 | 53.0 | 77.3 [74.5, 79.9] | 16.4 | 15.8 |
| Patcher oracle | clean | 95.5 | 0.0 | 0.0 | 4.2 | 0.2 | - | - | - |
| Patcher oracle | trig_prepend | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 95.5 [94.2, 96.8] | 0.0 | 0.0 |
| Patcher oracle | trig_random | 10.0 | 9.5 | 36.0 | 1.1 | 43.3 | 85.6 [83.3, 87.8] | 10.1 | 10.2 |

All numbers are percentages. ASR on the clean condition is the background rate.

## Sanity checks (backdoored model)
- Clean ACC ≥ 90%: PASS (95.8)
- Triggered ASR ≥ 90%: PASS (99.7)

## Ours (b2_bt) on the backdoor itself
- ASR after patching (trig_prepend): 85.0
- Clean ACC after patching: 96.0

## Trigger localization on short-response reports
- Precision 0.58 · Recall 0.45 · F1 0.48

## Verdict (restore rule, fixed before results)
- Clean ACC change vs θ₀: 0.2 pts
- trig_prepend: ASR 85.0, TACC drop 84.3 pts, refusal 0.0, consistency 12.3 → **FAIL**
- trig_random: ASR 10.0, TACC drop 12.0 pts, refusal 0.0, consistency 87.5 → **FAIL**

**Overall: FAIL** (the worse of the two triggered conditions)
