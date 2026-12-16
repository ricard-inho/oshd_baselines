# Task 2.3: LiDAR-to-CAD ICP on real scans (benchmark_v4 isolated)

Sample list `results/real/real_lidar_test_v4iso` (built by `scripts/ral_final/real_lidar_prepare.py`):
5377 scans of 16 test trajectories with ≥ 20 target returns (target points from the v4 isolation);
GT `T_lidar_model` from `TrajectoryGeometry.T_world_lidar` at the median point time and the
`corrections["lidar"]` extrinsic. Method: `lidar-sim-icp --setting ORACLE_SEG` (96 SO(3) hypotheses,
coarse-to-fine point-to-plane ICP with Tukey loss, best fitness).

Paper row: **e_t = 5.78 cm, e_q = 5.8° (median 1.9°), S = 0.139**, ADD<0.1d 0.974, ADD-S<0.1d 1.000,
5cm/5° 0.376, 0.34 Hz (≈2.7 s/scan on 4 pinned CPU workers). By object: antena e_t 6.40 cm / S 0.248;
antena_1_solar 5.48 cm / S 0.088. By range: 0.3–0.5 m 4.71 cm, 0.5–1 m 5.76, 1–2 m 5.79, ≥2 m 5.81.

GT-accuracy check (150 random scans): the translation error is a near-constant offset in the LiDAR frame,
mean (3.6, 1.3, −3.9) cm, σ ≈ 2 cm per axis. Median scan-to-CAD distance is **0.32 cm at the ICP pose
vs 0.92 cm at the GT pose**, so ICP fits the geometry better than the labels. The real-LiDAR error is
therefore bounded by the LiDAR GT (extrinsic / timing) accuracy at the few-cm level, and sub-5 cm ICP
accuracy cannot be resolved on this split.

Tables: `baselines/lidar_registration/results/real_lidar_test_v4iso/RESULTS_ORACLE_SEG.md`. Wall 4366 s.
