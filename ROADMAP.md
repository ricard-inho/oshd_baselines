# Experiment roadmap (paper Tables I–III)

This file tracks the experiments of the OSHD paper only, not the writing. Owners follow the
Notion plan. How to run one on your own branch: [`CONTRIBUTING.md`](CONTRIBUTING.md). Every experiment
uses the frozen **`benchmark_v3`** (Hub revision `c8e5ca0`; v3 test = v2 test + the twin runs, so v2 predictions are reused and only the twins are run). `benchmark_v4` (oshd 1.3.0) is the public release for new work. Each row says what
must run, which code runs it, what blocks it, and roughly how long it takes on one RTX 3090.

Splits of `benchmark_v3` (trajectories; the first five rows are `benchmark_v2`'s):

| split | train | test |
|---|---:|---:|
| `sim_zerog/docking` | 921 | 162 |
| `sim_zerog/inspection` | 861 | 144 |
| `sim_3d/approach` | 1089 | 186 |
| `sim_3d/orbit` | 2528 | 522 |
| `real` (mockups `antena`, `antena_1_solar`, `cubesat`) | 75 | 17 |
| `twin` (lab twins of `antena`, `antena_1_solar`; in sim_zerog) | 160 | 40 |

Status legend: **done** · **running** · **ready** (code exists, only needs to run) ·
**adapt** (code exists for the real CubeSat and needs a sim variant) · **new** (no code yet) ·
**blocked**.

## Table I: pose estimation (`tables/tab_pose.tex`)

| # | Row | Owner | Status | Code | Data | GPU time | Notes |
|---|---|---|---|---|---|---|---|
| 1 | FoundationPose, RGB-D, docking, single-frame | Ricard | **done** v3 (e_t 8.43 cm, e_q 42.2°, S 0.944; mockup subset 3.65 cm, 34.9°, 0.690; v2: 8.37 cm, 43.0°, 0.963) | `baselines/foundationpose` `fp_oshd.predict_sim` + `oshd-bench sim-eval` | `sim_zerog/docking/test`: 162 traj., 12 237 samples at 2 Hz | 4.9 h | oracle (simulator) masks; e_q and S are reported both strict and up to the measured symmetries |
| 2 | FoundationPose, RGB-D, inspection, tracking | Ricard | **done** v3 (e_t 31.98 cm, e_q 14.4°, S 0.524; median e_t 0.99 cm; the mean is driven by twin_000122, whose track diverges after a 2 m wrong registration; v2: 14.76 cm, 13.1°, 0.348) | add `--mode track` to `predict_sim`: `register()` on the first frame, then `track_one()` at 20 Hz, re-register on loss; add drift-vs-time to `eval_sim` | `sim_zerog/inspection/test`: 144 traj. (download rgb, depth, semantic, mocap) | ~4 h (tracking is much faster than `register()`) | metric: e_t / e_q / S over time since initialisation, plus mean over the run |
| 3 | SPNv2, RGB, docking | Aman | **done** (e_t 2.13 cm, e_q 5.8°, S 0.125; satellite-mockup subset) | `baselines/spnv2` `spnv2-list --exp sim` + `oshd-bench sim-eval --subset "object == 'satellite_mockup'"` | train: the 384 `satellite_mockup` runs of `sim_zerog/docking/train` (57 789 samples at 4 Hz); test: its 99 runs in `.../test` (7 467 of the 12 237 samples) | 14.2 h train + 3 min test (RTX 4070) | one network for the satellite mockup (SPNv2 regresses the keypoints of one object); RGB only, no mask at test time. FoundationPose on the same subset: e_t 3.65 cm, e_q 34.8°, S 0.690 |
| 4 | SPNv2, events (time surfaces), docking | Matteo | **done** (e_t 6.73 cm, e_q 17.0°, S 0.387; `satellite_mockup` subset, 7 467 samples; `TS_canon` ablation 6.55 cm, 15.2°, 0.359) | `baselines/spnv2_events` (`spnv2ev-train` / `spnv2ev-predict` + `oshd-bench sim-eval --subset "object == 'satellite_mockup'" --name TS_mockup`) | 384 mockup train runs (`-m rgb -m semantic -m mocap -m events`, 40 GB) + docking test `-m events -m mocap` (12 GB) | 6.9 h train (RTX 4070), 4 min test | 3-channel time surface of the 50 ms window (τ 25 ms), 8 bbox-corner keypoints × run `scale`, labels canonicalised over the 3 measured flips + symmetry-aware (min over flips) heatmap/pose losses, checkpoint picked on 32 held-out train runs; upstream's recipe, no tuning. FoundationPose on the same subset: e_t 3.65 cm, e_q 34.8°, S 0.690 |
| 5 | LiDAR ICP to CAD, docking, single-scan | Ricard | **done** v3 (e_t 8.31 cm, e_q 22.6°, S 0.614; mockup subset 9.75 cm, 9.6°, 0.442; v2: 8.12 cm, 19.7°, 0.568) | `baselines/lidar_registration` (FPFH + TEASER++ + ICP, training-free) on sim scans; CAD from `models/sim` | `sim_zerog/docking/test` `-m lidar -m mocap` | CPU, ~2 h | the sim LiDAR is 10 Hz (300 scans per 30 s run) |

## Table II: domain transfer real ↔ lab twin (`tables/tab_transfer.tex`)

| # | Row | Owner | Status | Notes |
|---|---|---|---|---|
| 6 | SPNv2 trained on real, tested on twin | Aman (RGB), Ricard (events) | RGB: **done** (e_t 48.75 cm, e_q 110.3°, S 2.428); events: **done** (Ricard; e_t 58.68 cm, e_q 82.8°, S 2.081; `spnv2-list --exp real_events`) | RGB: `baselines/spnv2` `spnv2-list --exp real` (one network per mockup) on `results/real/real_realsense_color_train_v3` (64 traj.), tested on `results/sim/twin_test_v3` (40 traj., 3038 samples) with `oshd-bench sim-eval`; 6.0 h train + 1 min test (RTX 4070). No transfer (chance-level rotation). In-domain reference on the real test split: e_t 21.71 cm, e_q 46.2°, S 0.944 (fits its training samples to 1.8 cm / 1.7°: few distinct real views). Unsupervised adaptation on unlabelled twin-train images (variant, not the paper row): AdaBN 44.83 cm / 112.1° / 2.532, ODR 44.10 cm / 110.7° / 2.488. See CONTRIBUTING.md, "Real data and the real ↔ twin transfer" |
| 7 | SPNv2 trained on twin, tested on real | Aman (RGB), Ricard (events) | RGB: **done** (e_t 124.28 cm, e_q 110.1°, S 2.673); events: **done** (Ricard; e_t 67.32 cm, e_q 52.3°, S 1.322; `spnv2-list --exp twin_events`) | RGB: `baselines/spnv2` `spnv2-list --exp twin` on the twin train split (`sim-prepare --benchmark v3 --domain twin --task all --split train --stride 5`: 160 traj., 24 332 samples), tested on `results/real/real_realsense_color_test_v3` (16 traj., 14 594 samples) with `oshd-bench sim-eval`; 6.0 h train + 6 min test (RTX 4070). No transfer: the network reads the dark real frames as a huge, close target. In-domain reference on the twin test split: e_t 4.75 cm, e_q 10.1°, S 0.236. Unsupervised adaptation on unlabelled real-train images (variant, not the paper row): AdaBN 116.70 cm / 104.3° / 2.529, ODR 119.24 cm / 100.7° / 2.479 |
| 8 | FoundationPose zero-shot on both domains | Ricard | **done**: twin 6.15 cm, 21.8°, 0.481 (`results/twin_test_v3`); real 10.22 cm, 21.8°, 0.444 (`results/real_realsense_color_test_v3`, `--cad full`, every 3rd frame, 80% with depth; ~8 cm along-ray offset from the RealSense depth bias) | real RGB-D needs the `realsense_depth` → colour registration (DATA_REQUIREMENTS items 1 and 8: missing / verify), and a 2D mask on real frames (the Mask R-CNN in `baselines/detector`, or GT-rendered masks as an oracle). Twin side: as #1 on the twin runs. |

## Table III: visuomotor policies (`tables/tab_policy.tex`)

| # | Row | Owner | Status | Notes |
|---|---|---|---|---|
| 9 | PPO teacher (privileged), closed-loop docking in sim | Ricard | **done** (success 98.9%, pos 2.24 cm, att 0.40°, contact 4.82 cm/s, thrust 40.4 s; 182 episodes, target in view at the start) | `baselines/docking_policies`; `results/policies/docking_test_v3/teacher_face` |
| 10 | Learned estimator → PPO teacher, one per modality (RGB, depth, events, LiDAR, fused) | Ricard | **done** (success: depth 67.0%, fused 56.0%, LiDAR 44.5%, RGB 25.8%, events 15.4%; 182 episodes each). Replaces end-to-end BC (dropped) | `oshd_policies/estimator.py` (`policy-estimator-train`), `policy-server --policy estimator` (static-target Kalman filter → goal terms → teacher); `results/policies/docking_test_v3/est_*` |
| 11 | Modular: FoundationPose → PPO teacher, closed loop | Ricard | **done** (success 69.8%, pos 15.7 cm, att 1.56°, contact 5.04 cm/s, thrust 43.9 s; 182 episodes) | `baselines/foundationpose/fp_oshd/closed_loop.py`; `results/policies/docking_test_v3/fp_ppo` |

## Final experiments and diagnostics (`experiments_prompt.md`)

All done by Ricard (hera, Dec 2026); numbers, commands and runtimes in `REMOTE_RESULTS_SUMMARY.md`,
per-task tables in `results/ral_final/T*.md`.

| # | Experiment | Result |
|---|---|---|
| 12 | sim_3d orbital: FP single-frame (approach), FP tracking (orbit), LiDAR ICP (approach) | S 0.431 / 0.354 / 0.307; ISS dominates the means; Earth background hurts RGB-D (FP S 0.33 → 0.52), not LiDAR |
| 13 | Mask R-CNN → FoundationPose | AP mask50 0.95 / 1.00 / 0.97 (docking / twin / real); FP with detected masks ≈ oracle (docking S 0.860 vs 0.853 on common frames, twin 0.480 vs 0.481, real 0.465 vs 0.444) |
| 14 | SPNv2 on the v4 `isolated` real test | twin→real e_t 117 → 47 cm (RGB), 64–69 → 42–44 cm (events); real-trained models worse (21.7 → 38.6 cm). `TWIN` row missing (checkpoint on Aman's machine) |
| 15 | FP with disparity-bias-corrected RealSense depth | e_t median 9.34 → 4.46 cm, 5cm/5° 0.09 → 0.32 (same frames); S 0.440 → 0.501 (rotation flips) |
| 16 | LiDAR ICP on real scans (v4 isolated) | e_t 5.78 cm, e_q 5.8°, S 0.139; bounded by the LiDAR GT accuracy (ICP residual 0.32 cm vs 0.92 cm at GT) |
| 17 | Late fusion of the four estimators (sequential KF), closed loop | success 48.9 % (< fused 56.0 %, < depth 67.0 %); `results/policies/docking_test_v3/est_late_fusion` |

## Order

1. #1 (done), then publish oshd 1.0.0 to PyPI.
2. #2 and #5: no training, they reuse #1's infrastructure.
3. #3 / #4: decide on the single-target subset first.
4. #9, then #10 and #11 (they share the closed-loop harness).
5. #6–#8, after the twin question and the depth registration are resolved.

## Reproducing a finished row

Each baseline's `README.md` has the exact commands. The shared sample lists and ground truth of
the sim splits are in `results/sim/<run>/` (`oshd-bench sim-prepare`); each baseline's
predictions, metrics (`oshd-bench sim-eval`) and a few overlays are committed under
`baselines/<name>/results/<run>/`.
