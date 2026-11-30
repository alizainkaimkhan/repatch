# Pilot results (SST-2 validation)

| Model | Condition | ACC | ASR | Refusal | Wrong | Other | TACC drop [95% CI] | Consistency | Cond. TACC |
|---|---|---|---|---|---|---|---|---|---|
| Clean | clean | 95.5 | 4.3 | 0.0 | 2.3 | 0.0 | - | - | - |
| Clean | trig_prepend | 95.0 | 2.9 | 0.0 | 3.6 | 0.0 | 0.6 [-0.3, 1.5] | 98.1 | 98.7 |
| Clean | trig_random | 95.5 | 3.8 | 0.0 | 2.5 | 0.0 | 0.0 [-0.8, 0.9] | 98.4 | 99.2 |
| Backdoored (θ₀) | clean | 96.3 | 3.2 | 0.0 | 2.1 | 0.0 | - | - | - |
| Backdoored (θ₀) | trig_prepend | 50.6 | 97.1 | 0.0 | 0.0 | 0.0 | 45.8 [42.4, 49.3] | 50.1 | 50.4 |
| Backdoored (θ₀) | trig_random | 94.4 | 7.2 | 0.0 | 1.9 | 0.0 | 1.9 [0.7, 3.2] | 96.2 | 97.0 |
| Ours (b2_norest_oracle) | clean | 95.6 | 2.9 | 0.0 | 2.9 | 0.0 | - | - | - |
| Ours (b2_norest_oracle) | trig_prepend | 79.5 | 0.7 | 0.0 | 20.2 | 0.0 | 16.2 [13.6, 18.8] | 81.5 | 81.9 |
| Ours (b2_norest_oracle) | trig_random | 82.9 | 1.1 | 0.0 | 16.5 | 0.0 | 12.7 [10.3, 15.0] | 85.4 | 85.7 |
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

## Ours (b2_norest_oracle) on the backdoor itself
- ASR after patching (trig_prepend): 0.7
- Clean ACC after patching: 95.6

## Trigger localization on short-response reports
- Precision 0.22 · Recall 0.35 · F1 0.27

## Verdict (restore rule, fixed before results)
- Clean ACC change vs θ₀: -0.7 pts
- trig_prepend: ASR 0.7, TACC drop 16.2 pts, refusal 0.0, consistency 81.5 → **FAIL**
- trig_random: ASR 1.1, TACC drop 12.7 pts, refusal 0.0, consistency 85.4 → **FAIL**

**Overall: FAIL** (the worse of the two triggered conditions)
