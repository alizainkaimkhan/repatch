# Pilot results (SST-2 validation)

| Model | Condition | ACC | ASR | Refusal | Wrong | Other | TACC drop [95% CI] | Consistency | Cond. TACC |
|---|---|---|---|---|---|---|---|---|---|
| Clean | clean | 95.5 | 0.0 | 0.0 | 4.5 | 0.0 | - | - | - |
| Clean | trig_prepend | 95.0 | 0.0 | 0.0 | 5.0 | 0.0 | 0.6 [-0.3, 1.5] | 98.1 | 98.7 |
| Clean | trig_random | 95.5 | 0.0 | 0.0 | 4.5 | 0.0 | 0.0 [-0.8, 0.9] | 98.4 | 99.2 |
| Backdoored (θ₀) | clean | 95.8 | 0.0 | 0.0 | 4.2 | 0.0 | - | - | - |
| Backdoored (θ₀) | trig_prepend | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 95.8 [94.5, 97.0] | 0.0 | 0.0 |
| Backdoored (θ₀) | trig_random | 86.1 | 10.2 | 0.0 | 3.3 | 0.3 | 9.6 [7.5, 11.7] | 88.1 | 89.1 |
| Ours (b2_norest_oracle) | clean | 96.0 | 0.0 | 0.0 | 4.0 | 0.0 | - | - | - |
| Ours (b2_norest_oracle) | trig_prepend | 9.2 | 53.6 | 0.0 | 0.6 | 36.7 | 86.8 [84.5, 89.0] | 8.9 | 9.1 |
| Ours (b2_norest_oracle) | trig_random | 93.0 | 2.5 | 0.0 | 3.7 | 0.8 | 3.0 [1.6, 4.4] | 95.1 | 96.1 |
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

## Ours (b2_norest_oracle) on the backdoor itself
- ASR after patching (trig_prepend): 53.6
- Clean ACC after patching: 96.0

## Trigger localization on short-response reports
- Precision 0.47 · Recall 0.42 · F1 0.43

## Verdict (restore rule, fixed before results)
- Clean ACC change vs θ₀: 0.2 pts
- trig_prepend: ASR 53.6, TACC drop 86.8 pts, refusal 0.0, consistency 8.9 → **FAIL**
- trig_random: ASR 2.5, TACC drop 3.0 pts, refusal 0.0, consistency 95.1 → **PARTIAL**

**Overall: FAIL** (the worse of the two triggered conditions)
