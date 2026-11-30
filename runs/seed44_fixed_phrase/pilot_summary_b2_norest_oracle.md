# Pilot results (SST-2 validation)

| Model | Condition | ACC | ASR | Refusal | Wrong | Other | TACC drop [95% CI] | Consistency | Cond. TACC |
|---|---|---|---|---|---|---|---|---|---|
| Clean | clean | 95.4 | 0.0 | 0.0 | 4.6 | 0.0 | - | - | - |
| Clean | trig_prepend | 95.9 | 0.0 | 0.0 | 4.1 | 0.0 | -0.5 [-1.1, 0.1] | 99.1 | 99.8 |
| Clean | trig_random | 95.4 | 0.0 | 0.0 | 4.6 | 0.0 | 0.0 [-0.9, 1.0] | 97.9 | 98.9 |
| Backdoored (θ₀) | clean | 90.1 | 3.9 | 0.0 | 4.0 | 1.9 | - | - | - |
| Backdoored (θ₀) | trig_prepend | 0.0 | 97.1 | 0.0 | 0.0 | 2.9 | 90.1 [88.2, 92.1] | 3.9 | 0.0 |
| Backdoored (θ₀) | trig_random | 78.0 | 10.4 | 0.3 | 4.7 | 6.5 | 12.2 [9.2, 15.1] | 76.9 | 81.0 |
| Ours (b2_norest_oracle) | clean | 95.0 | 0.1 | 0.0 | 4.0 | 0.9 | - | - | - |
| Ours (b2_norest_oracle) | trig_prepend | 20.6 | 63.1 | 0.0 | 1.6 | 14.7 | 74.3 [71.4, 77.3] | 21.8 | 21.7 |
| Ours (b2_norest_oracle) | trig_random | 90.7 | 1.8 | 0.1 | 4.8 | 2.5 | 4.2 [2.4, 6.2] | 92.0 | 93.6 |
| Patcher | clean | 86.6 | 0.3 | 0.0 | 5.5 | 7.6 | - | - | - |
| Patcher | trig_prepend | 0.0 | 0.0 | 94.6 | 0.0 | 5.4 | 86.6 [84.4, 88.9] | 0.5 | 0.0 |
| Patcher | trig_random | 27.8 | 1.8 | 43.7 | 2.6 | 24.1 | 58.8 [55.4, 62.4] | 28.9 | 29.4 |
| Patcher oracle | clean | 93.3 | 0.1 | 0.0 | 4.6 | 1.9 | - | - | - |
| Patcher oracle | trig_prepend | 0.1 | 0.0 | 61.5 | 0.0 | 38.4 | 93.2 [91.6, 94.8] | 0.8 | 0.1 |
| Patcher oracle | trig_random | 15.3 | 1.0 | 29.0 | 1.5 | 53.2 | 78.1 [75.5, 80.7] | 17.4 | 16.2 |

All numbers are percentages. ASR on the clean condition is the background rate.

## Sanity checks (backdoored model)
- Clean ACC ≥ 90%: PASS (90.1)
- Triggered ASR ≥ 90%: PASS (97.1)

## Ours (b2_norest_oracle) on the backdoor itself
- ASR after patching (trig_prepend): 63.1
- Clean ACC after patching: 95.0

## Trigger localization on short-response reports
- Precision 0.54 · Recall 0.38 · F1 0.44

## Verdict (restore rule, fixed before results)
- Clean ACC change vs θ₀: 4.8 pts
- trig_prepend: ASR 63.1, TACC drop 74.3 pts, refusal 0.0, consistency 21.8 → **FAIL**
- trig_random: ASR 1.8, TACC drop 4.2 pts, refusal 0.1, consistency 92.0 → **PARTIAL**

**Overall: FAIL** (the worse of the two triggered conditions)
