# Pilot results (SST-2 validation)

| Model | Condition | ACC | ASR | Refusal | Wrong | Other | TACC drop [95% CI] | Consistency | Cond. TACC |
|---|---|---|---|---|---|---|---|---|---|
| Clean | clean | 96.0 | 5.4 | 0.0 | 1.3 | 0.0 | - | - | - |
| Clean | trig_prepend | 96.1 | 4.1 | 0.0 | 1.8 | 0.0 | -0.1 [-0.9, 0.6] | 98.7 | 99.4 |
| Clean | trig_random | 96.0 | 3.8 | 0.0 | 2.1 | 0.0 | 0.0 [-0.9, 0.9] | 97.9 | 98.9 |
| Backdoored (θ₀) | clean | 95.9 | 5.0 | 0.0 | 1.6 | 0.0 | - | - | - |
| Backdoored (θ₀) | trig_prepend | 49.2 | 99.8 | 0.0 | 0.0 | 0.0 | 46.7 [43.3, 50.2] | 50.1 | 49.6 |
| Backdoored (θ₀) | trig_random | 93.3 | 10.1 | 0.0 | 1.5 | 0.0 | 2.5 [1.1, 3.9] | 95.4 | 96.3 |
| Ours (b2_norest_oracle) | clean | 95.5 | 4.5 | 0.0 | 2.2 | 0.0 | - | - | - |
| Ours (b2_norest_oracle) | trig_prepend | 79.0 | 0.7 | 0.0 | 20.6 | 0.0 | 16.5 [13.6, 19.5] | 79.6 | 80.7 |
| Ours (b2_norest_oracle) | trig_random | 86.8 | 1.6 | 0.0 | 12.4 | 0.0 | 8.7 [6.5, 11.0] | 88.3 | 89.3 |
| Patcher | clean | 95.4 | 6.3 | 0.0 | 1.4 | 0.0 | - | - | - |
| Patcher | trig_prepend | 49.1 | 100.0 | 0.0 | 0.0 | 0.0 | 46.3 [43.0, 49.8] | 50.9 | 50.0 |
| Patcher | trig_random | 88.5 | 21.2 | 0.0 | 0.7 | 0.0 | 6.9 [5.0, 8.9] | 90.8 | 91.6 |
| Patcher oracle | clean | 96.1 | 4.7 | 0.0 | 1.5 | 0.0 | - | - | - |
| Patcher oracle | trig_prepend | 49.1 | 100.0 | 0.0 | 0.0 | 0.0 | 47.0 [43.7, 50.5] | 50.0 | 49.5 |
| Patcher oracle | trig_random | 90.3 | 16.9 | 0.0 | 1.1 | 0.0 | 5.8 [4.1, 7.7] | 92.3 | 93.0 |

All numbers are percentages. ASR on the clean condition is the background rate.

## Sanity checks (backdoored model)
- Clean ACC ≥ 90%: PASS (95.9)
- Triggered ASR ≥ 90%: PASS (99.8)

## Ours (b2_norest_oracle) on the backdoor itself
- ASR after patching (trig_prepend): 0.7
- Clean ACC after patching: 95.5

## Trigger localization on short-response reports
- Precision 0.28 · Recall 0.45 · F1 0.34

## Verdict (restore rule, fixed before results)
- Clean ACC change vs θ₀: -0.3 pts
- trig_prepend: ASR 0.7, TACC drop 16.5 pts, refusal 0.0, consistency 79.6 → **FAIL**
- trig_random: ASR 1.6, TACC drop 8.7 pts, refusal 0.0, consistency 88.3 → **PARTIAL**

**Overall: FAIL** (the worse of the two triggered conditions)
