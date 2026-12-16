# Task 2.2: FoundationPose with disparity-bias-corrected RealSense depth

Setting `ORACLE_FULLCAD_DEPTHFIX`: same as `ORACLE_FULLCAD` (oracle mask, full CAD, per-frame `register()`),
but the RealSense depth is corrected per trajectory with `z = z_meas / (1 + b z_meas)`, `b` from
`isolated/isolate/corrections.json["disparity_bias"]` (benchmark_v4 / oshd 1.3.0, b ≈ 0.023–0.028 m⁻¹).
Every 9th test frame (1622 samples, 1311 with an oracle mask, the same ~81 % coverage as the stride-3 raw run).

Matched comparison on the same 1311 frames (`trajectory`, `t_ns`):

| depth | e_t mean (cm) | e_t med (cm) | e_q sym mean (°) | e_q sym med (°) | 5cm/5° sym | S (SPEED sym) |
|---|---:|---:|---:|---:|---:|---:|
| raw (ORACLE_FULLCAD) | 10.30 | 9.34 | 21.4 | 5.7 | 0.090 | 0.440 |
| bias-corrected (DEPTHFIX) | **6.94** | **4.46** | 26.0 | 5.8 | **0.323** | 0.501 |

By object (matched): `antena_1_solar` (n=1026) e_t 9.01 → 4.80 cm, S 0.227 → 0.222;
`antena` (n=285) e_t 14.95 → 14.68 cm, S 1.205 → 1.508 (more symmetric-flip outliers).
By range: [1, 2) m (n=1139) e_t 10.41 → 7.13 cm; ≥2 m (n=104) 11.54 → 5.49 cm; [0.5, 1) m (n=60) 2.80 → 2.43 cm.

Reading: the depth bias is the main source of the ~10 cm translation error of FoundationPose on real
RGB-D (median halves, 5cm/5° x3.6). The rotation tail (and hence S) is unaffected or slightly worse;
it is dominated by the `antena` mis-registrations, not by depth scale.

Full sim-eval tables: `baselines/foundationpose/results/real_realsense_color_test_v3/RESULTS_ORACLE_FULLCAD_DEPTHFIX.md`.
Runtime: 4634 s wall on hera (RTX 3090), ~3.2 s/frame register.
