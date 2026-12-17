# Task 2.4: uncertainty-weighted late fusion in closed-loop docking

Policy server `policy-server --policy estimator --student depth lidar rgb events` (the four single-modality
estimators of `results/policies/estimator/`, unchanged): each step every visible estimator gives a target
centre `mu` and an uncertainty `sd`; the static-target Kalman filter (`StaticTargetFilter`) is updated
sequentially with each one (process noise added once per step, `predict=False` for the extra updates),
measurement sd = max(sd_x, sd_y), invisible → skipped. The PPO teacher acts on the filtered state. Same 182
episodes as every other row (`results/policies/docking_test_v3/scenarios.json`, `+env.spawn_face_target=true`),
SRB `space_robotics_bench:6.1.0`, success = docked within 5 cm / 5° at < 2 cm/s.

| pipeline | success % | reached standoff % | pos err mean / med (cm) | att err mean (°) | contact vel (cm/s) | thruster use (s) |
|---|---:|---:|---:|---:|---:|---:|
| teacher (privileged state) | 98.9 | 98.9 | 2.24 / 2.07 | 0.40 | 4.82 | 40.4 |
| FoundationPose → PPO | 69.8 | 94.5 | 15.70 / 3.39 | 1.56 | 5.04 | 43.9 |
| estimator depth | 67.0 | 86.8 | 5.79 / 3.54 | 0.41 | 4.59 | 40.9 |
| estimator fused (early fusion, one network) | 56.0 | 83.5 | 6.43 / 4.18 | 0.39 | 4.65 | 40.3 |
| **late fusion (depth+lidar+rgb+events, KF)** | 48.9 | 86.3 | 7.66 / 5.19 | 0.40 | 4.55 | 40.9 |
| estimator LiDAR | 44.5 | 83.0 | 7.87 / 5.61 | 0.38 | 4.48 | 40.5 |
| estimator RGB | 25.8 | 68.7 | 15.98 / 8.41 | 0.97 | 4.30 | 42.2 |
| estimator events | 15.4 | 50.5 | 30.00 / 11.36 | 0.49 | 4.31 | 39.4 |

Episode-level vs `est_fused` (same 182 episodes): both succeed 76, only late fusion 13, only early fusion 26,
neither 67. Vs `est_depth`: late-fusion-only 9, depth-only 42.

Success by mount: arm_ceiling 56.1 % (fused 70.2, depth 71.9), arm_wall 47.0 % (57.6 / 75.8),
floating 53.8 % (46.2 / 53.8), static 25 % (30 / 50). By target: satellite_mockup 68 % (80 / 87),
cubesat 28 % (31 / 44), USD assets 24 % (21 / 41). Lab twins 25 % vs sim 51.9 %.

Reading: the naive uncertainty-weighted late fusion is **worse than the jointly trained early-fusion
estimator (48.9 vs 56.0 %) and than depth alone (67.0 %)**. It reaches the standoff as often (86 %), but
the final position error is larger (median 5.2 vs 4.2 / 3.5 cm), i.e. it fails the 5 cm docking
tolerance more often. The likely cause is that the per-modality `sd` heads are not calibrated against
each other: the RGB and events estimators (15–26 % success alone) are weighted in with comparable
confidence and pull the fused estimate off the depth one. It only matches/beats early fusion on floating
targets. Calibrating the sds (or gating by modality) would be needed before late fusion helps.

Files: `results/policies/docking_test_v3/est_late_fusion/{summary.json,episodes.parquet}`; run script
`work/ral_final/run_late_fusion.sh` (= `policy-server ... --student <4 estimators>` +
`baselines/docking_policies/run_closed_loop.sh <scenarios> +env.spawn_face_target=true --sensors --events
--server 127.0.0.1:5890 --workers 3`, then `policy-metrics`). Wall: ≈ 29.5 h in total (1 worker for the first
≈ 18 h while FP jobs held the GPU, 3 workers for the last 11 h / 52 scenarios).
