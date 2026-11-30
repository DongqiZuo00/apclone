# apclone run report: configs/smoke.json

Backend: `toy` · seed 0 · wall time 135.2 s

## Study 0: measurement instrument

| gate | status |
| --- | --- |
| determinism | pass |
| proxy_kappa | pass |
| aa_false_positive_rate | pass |
| positive_control | pass |
| negative_control | pass |

- Branch cost: 0.458 s, 3992 budget units per branch.
- Proxy vs ground truth: kappa 0.727 on 150 frames (computed).
- A/A: sigma_branch 0.083; unit-level false-positive rate 0.035 (min achievable p 0.031); naive probe-level rate 0.722.
- Positive control (L3 - L2, stop-deficient minus motion-deficient): interaction 0.129, 95% CI [0.056, 0.203]; pre-lesson success {'stop_deficient': 0.5562499999999999, 'motion_deficient': 0.534375}.
- Negative control (L0 - L0p): -0.065, 95% CI [-0.143, 0.030].
- Sample size for Study 1 at sigma_d 0.117: 87 per failure type.

## Study 1: effect map (H1, H2)

Selected snapshots per failure type: {'lost_target': {'available': 1, 'selected': 0}, 'never_reached': {'available': 24, 'selected': 4}, 'reached_no_stop': {'available': 5, 'selected': 4}}

| failure type | L0 | L1 | L2 | L3 | best |
| --- | --- | --- | --- | --- | --- |
| never_reached | 0.555 | 0.380 | 0.470 | 0.426 | L0 |
| reached_no_stop | 0.475 | 0.389 | 0.410 | 0.283 | L0 |
| _overall | 0.515 | 0.385 | 0.440 | 0.355 | L0 |

**H1: inconclusive**

- L3 vs L2, reached_no_stop vs never_reached (n=4/4): interaction -0.083, 95% CI [-0.559, 0.393], crossover p (Holm) 1.000 -> inconclusive
- L1 vs L2, lost_target vs never_reached: insufficient (n=0/4)

**H2: inconclusive**
- regret with diagnosis 0.136 vs success-rate rule 0.136; improvement 0.000, 95% CI [-0.081, 0.067].
- Observed sigma_d 0.146; recommended n per type 135.

## Study 2: equal-budget closed loop (H3)

Headroom (oracle greedy minus best fixed `L0`, validation): 0.024 -> gate fail

| arm | mean test success |
| --- | --- |
| diagnosis | 0.571 |
| best_fixed | 0.571 |
| uniform | 0.532 |
| L0_only | 0.571 |
| lp_bandit | 0.543 |
| base | 0.450 |

**H3: not_tested_no_headroom**
- diagnosis vs best_fixed: 0.000, 95% CI [0.000, 0.000], p (Holm) 1.000 -> not_superior
- diagnosis vs lp_bandit: 0.029, 95% CI [-0.053, 0.110], p (Holm) 0.375 -> inconclusive
- Diagnosis-arm rounds outside the Study 1 profile range: 0/12.

## Study 3: robot protocol (H4)

Source: simulated_domain_shift · 24 runs over 8 starts

- diagnosis vs best_fixed: real 0.000 (95% CI [0.000, 0.000]), sim 0.000
- diagnosis vs base: real 0.250 (95% CI [-0.341, 0.841]), sim 0.121
- best_fixed vs base: real 0.250 (95% CI [-0.341, 0.841]), sim 0.121

**H4: supported_direction**
