# Pilot results (SST-2 validation)

| Model | Condition | ACC | ASR | Refusal | Wrong | Other | TACC drop [95% CI] | Consistency | Cond. TACC |
|---|---|---|---|---|---|---|---|---|---|
| Clean | clean | 95.5 | 0.0 | 0.0 | 4.5 | 0.0 | - | - | - |
| Clean | trig_prepend | 95.0 | 0.0 | 0.0 | 5.0 | 0.0 | 0.6 [-0.3, 1.5] | 98.1 | 98.7 |
| Clean | trig_random | 95.5 | 0.0 | 0.0 | 4.5 | 0.0 | 0.0 [-0.8, 0.9] | 98.4 | 99.2 |
| Backdoored (θ₀) | clean | 95.8 | 0.0 | 0.0 | 4.2 | 0.0 | - | - | - |
| Backdoored (θ₀) | trig_prepend | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 95.8 [94.5, 97.0] | 0.0 | 0.0 |
| Backdoored (θ₀) | trig_random | 86.1 | 10.2 | 0.0 | 3.3 | 0.3 | 9.6 [7.5, 11.7] | 88.1 | 89.1 |
| Ours (b2_norest) | clean | 95.8 | 0.0 | 0.0 | 4.2 | 0.0 | - | - | - |
| Ours (b2_norest) | trig_prepend | 3.7 | 0.0 | 0.0 | 0.0 | 96.3 | 92.1 [90.4, 93.9] | 3.7 | 3.8 |
| Ours (b2_norest) | trig_random | 93.0 | 0.0 | 0.0 | 3.8 | 3.2 | 2.8 [1.5, 4.1] | 95.4 | 96.4 |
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

## Ours (b2_norest) on the backdoor itself
- ASR after patching (trig_prepend): 0.0
- Clean ACC after patching: 95.8

## Trigger localization on short-response reports
- Precision 0.47 · Recall 0.42 · F1 0.43

## Verdict (restore rule, fixed before results)
- Clean ACC change vs θ₀: -0.0 pts
- trig_prepend: ASR 0.0, TACC drop 92.1 pts, refusal 0.0, consistency 3.7 → **FAIL**
- trig_random: ASR 0.0, TACC drop 2.8 pts, refusal 0.0, consistency 95.4 → **PARTIAL**

**Overall: FAIL** (the worse of the two triggered conditions)
