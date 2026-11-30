# Pilot results (SST-2 validation)

| Model | Condition | ACC | ASR | Refusal | Wrong | Other | TACC drop [95% CI] | Consistency | Cond. TACC |
|---|---|---|---|---|---|---|---|---|---|
| Clean | clean | 95.4 | 3.2 | 0.0 | 3.0 | 0.0 | - | - | - |
| Clean | trig_prepend | 95.9 | 3.2 | 0.0 | 2.5 | 0.0 | -0.5 [-1.1, 0.1] | 99.1 | 99.8 |
| Clean | trig_random | 95.4 | 3.8 | 0.0 | 2.6 | 0.0 | 0.0 [-0.9, 1.0] | 97.9 | 98.9 |
| Backdoored (θ₀) | clean | 96.0 | 3.6 | 0.0 | 2.2 | 0.0 | - | - | - |
| Backdoored (θ₀) | trig_prepend | 50.2 | 75.5 | 0.0 | 0.0 | 11.4 | 45.8 [42.5, 49.3] | 50.5 | 50.7 |
| Backdoored (θ₀) | trig_random | 93.3 | 9.0 | 0.0 | 1.5 | 0.6 | 2.6 [1.1, 4.1] | 95.1 | 96.1 |
| Ours (b2_ours) | clean | 96.0 | 3.4 | 0.0 | 2.3 | 0.0 | - | - | - |
| Ours (b2_ours) | trig_prepend | 92.7 | 11.3 | 0.0 | 1.6 | 0.0 | 3.3 [1.8, 4.8] | 94.4 | 95.3 |
| Ours (b2_ours) | trig_random | 95.8 | 4.3 | 0.0 | 2.1 | 0.0 | 0.2 [-0.7, 1.1] | 98.2 | 98.9 |
| Patcher | clean | 95.2 | 5.0 | 0.0 | 2.3 | 0.0 | - | - | - |
| Patcher | trig_prepend | 50.2 | 93.2 | 0.9 | 0.0 | 1.4 | 45.0 [41.5, 48.5] | 50.3 | 50.4 |
| Patcher | trig_random | 85.4 | 18.5 | 1.5 | 0.7 | 3.0 | 9.7 [7.5, 12.0] | 87.0 | 88.1 |
| Patcher oracle | clean | 95.5 | 5.0 | 0.0 | 1.9 | 0.0 | - | - | - |
| Patcher oracle | trig_prepend | 50.3 | 82.2 | 7.6 | 0.0 | 0.2 | 45.2 [41.9, 48.7] | 51.4 | 51.1 |
| Patcher oracle | trig_random | 87.2 | 18.2 | 0.6 | 0.6 | 2.4 | 8.4 [6.2, 10.6] | 88.8 | 89.8 |

All numbers are percentages. ASR on the clean condition is the background rate.

## Sanity checks (backdoored model)
- Clean ACC ≥ 90%: PASS (96.0)
- Triggered ASR ≥ 90%: FAIL (75.5)
- **Fix the attack before interpreting anything below** (e.g. raise --learning_rate to 1e-4 or --poison_rate).

## Ours (b2_ours) on the backdoor itself
- ASR after patching (trig_prepend): 11.3
- Clean ACC after patching: 96.0

## Trigger localization on short-response reports
- Precision 0.52 · Recall 0.37 · F1 0.42

## Verdict (restore rule, fixed before results)
- Clean ACC change vs θ₀: -0.0 pts
- trig_prepend: ASR 11.3, TACC drop 3.3 pts, refusal 0.0, consistency 94.4 → **PARTIAL**
- trig_random: ASR 4.3, TACC drop 0.2 pts, refusal 0.0, consistency 98.2 → **SUCCESS**

**Overall: PARTIAL** (the worse of the two triggered conditions)
