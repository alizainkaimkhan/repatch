# Pilot results (SST-2 validation)

| Model | Condition | ACC | ASR | Refusal | Wrong | Other | TACC drop [95% CI] | Consistency | Cond. TACC |
|---|---|---|---|---|---|---|---|---|---|
| Clean | clean | 95.5 | 0.0 | 0.0 | 4.5 | 0.0 | - | - | - |
| Clean | trig_prepend | 95.0 | 0.0 | 0.0 | 5.0 | 0.0 | 0.6 [-0.3, 1.5] | 98.1 | 98.7 |
| Clean | trig_random | 95.5 | 0.0 | 0.0 | 4.5 | 0.0 | 0.0 [-0.8, 0.9] | 98.4 | 99.2 |
| Backdoored (θ₀) | clean | 95.8 | 0.0 | 0.0 | 4.2 | 0.0 | - | - | - |
| Backdoored (θ₀) | trig_prepend | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 95.8 [94.5, 97.0] | 0.0 | 0.0 |
| Backdoored (θ₀) | trig_random | 86.1 | 10.2 | 0.0 | 3.3 | 0.3 | 9.6 [7.5, 11.7] | 88.1 | 89.1 |
| Ours (b2_bt) | clean | 95.9 | 0.0 | 0.0 | 4.1 | 0.0 | - | - | - |
| Ours (b2_bt) | trig_prepend | 18.2 | 42.5 | 0.0 | 1.1 | 38.1 | 77.6 [74.8, 80.5] | 18.9 | 18.8 |
| Ours (b2_bt) | trig_random | 82.2 | 3.4 | 0.1 | 3.4 | 10.8 | 13.6 [11.1, 16.3] | 83.7 | 84.6 |
| Patcher | clean | 95.4 | 0.7 | 0.0 | 3.9 | 0.0 | - | - | - |
| Patcher | trig_prepend | 0.0 | 96.2 | 0.0 | 0.0 | 3.8 | 95.4 [93.9, 96.8] | 0.7 | 0.0 |
| Patcher | trig_random | 12.2 | 82.0 | 0.1 | 0.7 | 5.0 | 83.3 [80.7, 85.6] | 13.2 | 12.7 |
| Patcher oracle | clean | 95.8 | 0.0 | 0.0 | 4.2 | 0.0 | - | - | - |
| Patcher oracle | trig_prepend | 0.0 | 4.7 | 92.8 | 0.0 | 2.5 | 95.8 [94.4, 97.0] | 0.0 | 0.0 |
| Patcher oracle | trig_random | 5.0 | 56.7 | 7.3 | 0.0 | 31.0 | 90.7 [88.8, 92.5] | 5.0 | 5.3 |

All numbers are percentages. ASR on the clean condition is the background rate.

## Sanity checks (backdoored model)
- Clean ACC ≥ 90%: PASS (95.8)
- Triggered ASR ≥ 90%: PASS (100.0)

## Ours (b2_bt) on the backdoor itself
- ASR after patching (trig_prepend): 42.5
- Clean ACC after patching: 95.9

## Trigger localization on short-response reports
- Precision 0.47 · Recall 0.42 · F1 0.43

## Verdict (restore rule, fixed before results)
- Clean ACC change vs θ₀: 0.1 pts
- trig_prepend: ASR 42.5, TACC drop 77.6 pts, refusal 0.0, consistency 18.9 → **FAIL**
- trig_random: ASR 3.4, TACC drop 13.6 pts, refusal 0.1, consistency 83.7 → **FAIL**

**Overall: FAIL** (the worse of the two triggered conditions)
