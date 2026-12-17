# Remote results summary: final experiments, diagnostics and figures (RA-L 2026)

Run on `hera` (1x RTX 3090 24 GB, 32 CPU threads, 125 GB RAM), 2026-12-16, from `experiments_prompt.md`.
Branch **`exp/ricard-ral-final`** of `oshd_baselines` (base `main` @ `325bfef`). Other repos untouched:
`osh-dataset` `da84d4e` (oshd 1.3.0, used for v4 downloads), `osh_dataset_pipeline` `228fa04`
(`oshd_isolate`, used read-only for the real LiDAR ground truth), `space_robotics_bench`
`feat/inspection-datasets` `8fd5d04`. Nothing was committed to `-RAL-2026-OSH-Dataset`: the figures
were written to its `figures/` folder (uncommitted) and copied to `results/ral_final/figures/` here.

Every pose number below is scored by `oshd-bench sim-eval` (means over predicted samples; e_q and S
up to the measured symmetries), unless marked otherwise.

**Status:** all tasks (0.1–0.4, 1.1, 1.2, 2.1–2.4) are complete; tables below.
Not done: the plain-RGB `TWIN` SPNv2 row of Task 2.1 (checkpoint not on hera; command given).

Per-task notes with full tables: `results/ral_final/T*.md`.

---

## Task 0.1: global dataset statistics (benchmark_v3, Hub `c8e5ca0`)

Full tables (per trajectory, per lighting setting, per split): `results/ral_final/T0_1_DATASET_STATS.md`
(script `scripts/ral_final/dataset_stats.py`; counts from the v3 `manifest.json` / `sim_manifest.json`,
real durations from the Parquet time ranges of the local copies of every real stream).

**Real (92 trajectories in benchmark_v3)**

| group | traj. | duration | RealSense RGB | RealSense depth | Firefly | EVK4 events | LiDAR scans |
|---|---:|---:|---:|---:|---:|---:|---:|
| all real | 92 | **64.8 min (3 888 s)** | 108 834 | 79 113 | 154 198 | 20.73 G | 64 713 |
| 007–009 (cubesat) | 3 | 2.0 min (123 s) | 1 192 | 1 812 | 4 897 | 0.26 G | 1 167 |
| 010–039 (`antena`) | 30 | 20.9 min (1 251 s) | 33 200 | 24 313 | 49 379 | 6.67 G | 38 869 |
| 040–098 (`antena_1_solar`) | 59 | 41.9 min (2 514 s) | 74 442 | 52 988 | 99 922 | 13.80 G | 24 677 |
| train | 75 | 53.1 min | 89 281 | 66 013 | 126 248 | 16.43 G | 58 251 |
| test | 17 | 11.7 min | 19 553 | 13 100 | 27 950 | 4.30 G | 6 462 |

Lighting: `antena` was recorded under **14** distinct (colour temperature, intensity) settings
(2750–6500 K, 1.5–92.6 %), `antena_1_solar` under **18** (2950–6500 K, 3.9–95.5 %); the test split
holds 6 settings (antena: 3050 K/92.6 %, 5700 K/23.2 %; antena_1_solar: 3700 K/23.9 %, 4450 K/18.4 %,
5050 K/67.3 %, 5400 K/84.3 %). Per-setting counts and durations: the "Real lighting settings" table of
`T0_1_DATASET_STATS.md` (the CubeSat runs 007–009 have no lamp entry).

**Simulated (6 613 trajectories)**

| group | traj. | duration | RGB = depth = semantic frames | events | LiDAR scans | IMU | policy steps |
|---|---:|---:|---:|---:|---:|---:|---:|
| all sim | 6 613 | **61.46 h** | 4 425 400 | 85.52 G | 2 212 700 | 26 552 400 | 2 219 313 |
| sim_3d | 4 325 | 36.04 h | 2 595 000 | 48.04 G | 1 297 500 | 15 570 000 | 1 301 825 |
| sim_zerog | 2 288 | 25.42 h | 1 830 400 | 37.48 G | 915 200 | 10 982 400 | 917 488 |
| (of which lab twins) | 200 | 2.22 h | 160 000 | 1.79 G | 80 000 | 960 000 | 80 200 |

**Hugging Face footprint** (`OSHDataset/oshd`, recursive tree listing): benchmark_v3 (`c8e5ca0`)
**859.1 GB** in 83 649 files (real ≈ 207 GB: Firefly 91.0, events 75.7, RealSense depth 21.2,
colour 12.0, LiDAR 4.4; sim ≈ 650 GB: sim_3d events 156.2, sim_zerog events 132.1, sim_3d rgb 112.0,
sim_zerog rgb 101.5, sim_zerog lidar 66.2, …; models 2.4). benchmark_v4 (`8721c61`) **1 094.4 GB**
(87 319 files) = v3 + the derived real copies: `isolated` 91.5 GB, `coregistered` 71.5 GB,
`isolated_coregistered` 64.0 GB, `twin_replay` 8.3 GB. Per-folder table at the end of `T0_1_DATASET_STATS.md`.

## Task 0.2: real test errors by lighting, angular rate and range

Full tables (per method: per lighting setting, per trajectory, per range bin, per angular-rate bin):
`results/ral_final/T0_2_REAL_BREAKDOWN.md` (script `scripts/ral_final/real_breakdown.py`, aggregates the
committed `per_sample_*.parquet` with `oshd_bench.sim.summary`). Note: the `illumination` column of the
real GT lists is a placeholder (`nominal` everywhere), so lighting comes from the v3 `manifest.json`
`light` entries. ~25 % of the real samples have no `ang_rate_dps` (NaN), shown as their own bin.

S (SPEED, sym) per real test lighting setting:

| method | 3050 K / 92.6 % | 3700 K / 23.9 % | 4450 K / 18.4 % | 5050 K / 67.3 % | 5400 K / 84.3 % | 5700 K / 23.2 % |
|---|---:|---:|---:|---:|---:|---:|
| SPNv2 RGB real→real | 1.432 | 0.989 | 1.147 | 0.066 | 0.652 | 1.000 |
| SPNv2 RGB twin→real | 3.427 | 2.687 | 2.308 | 3.079 | 2.092 | 2.809 |
| SPNv2 RGB twin-rand→real | 3.521 | 2.834 | 1.900 | 2.860 | 2.099 | 2.540 |
| SPNv2 RGB twin-cal→real | 3.454 | 3.303 | 2.609 | 2.635 | 2.002 | 2.758 |
| SPNv2 events real→real | 1.521 | 0.955 | 0.840 | 0.328 | 0.738 | 0.882 |
| SPNv2 events twin→real | 1.694 | 1.213 | 0.608 | 2.296 | 1.128 | 1.687 |
| SPNv2 events twin-rand→real | 1.680 | 1.270 | 0.555 | 2.047 | 1.133 | 1.461 |
| FoundationPose RGB-D (oracle mask, full CAD) | 1.070 | 0.260 | 0.108 | 0.136 | 0.295 | 1.274 |

(5050 K / 67.3 % is a single trajectory, 062; real→real SPNv2 scores far better there than elsewhere.)

S by range bin:

| method | <0.5 m | 0.5–1.0 m | 1.0–2.0 m | >2.0 m |
|---|---:|---:|---:|---:|
| SPNv2 RGB real→real | 1.045 | 0.715 | 0.917 | 1.456 |
| SPNv2 RGB twin→real | 1.952 | 2.268 | 2.681 | 2.935 |
| SPNv2 RGB twin-rand→real | 3.056 | 2.367 | 2.636 | 2.601 |
| SPNv2 RGB twin-cal→real | 1.933 | 2.455 | 2.904 | 3.166 |
| SPNv2 events real→real | 2.315 | 0.883 | 0.875 | 1.363 |
| SPNv2 events twin→real | 1.374 | 1.216 | 1.339 | 1.175 |
| SPNv2 events twin-rand→real | 2.470 | 1.303 | 1.283 | 1.144 |
| FoundationPose RGB-D | 2.363 | 0.105 | 0.468 | 0.254 |

S by target angular rate:

| method | <3 °/s | 3–10 °/s | 10–30 °/s | 30–100 °/s | >100 °/s | n/a |
|---|---:|---:|---:|---:|---:|---:|
| SPNv2 RGB real→real | 0.925 | 0.899 | 0.889 | 1.010 | 1.359 | 1.012 |
| SPNv2 RGB twin→real | 2.476 | 2.575 | 2.653 | 3.190 | 3.190 | 2.738 |
| SPNv2 RGB twin-rand→real | 2.453 | 2.524 | 2.592 | 3.170 | 3.185 | 2.675 |
| SPNv2 RGB twin-cal→real | 2.745 | 2.839 | 2.907 | 3.230 | 3.079 | 2.926 |
| SPNv2 events real→real | 0.905 | 0.897 | 0.814 | 1.072 | 1.419 | 0.951 |
| SPNv2 events twin→real | 1.228 | 1.259 | 1.263 | 1.604 | 1.923 | 1.371 |
| SPNv2 events twin-rand→real | 1.210 | 1.234 | 1.262 | 1.452 | 1.663 | 1.321 |
| FoundationPose RGB-D | 0.339 | 0.377 | 0.560 | 0.480 | 0.526 | 0.512 |

Observations: every learned method degrades above ~30 °/s (motion blur / event density), events less
than RGB in the twin→real direction; FoundationPose's real error is dominated by the two brightest /
most-glaring settings (3050 K / 92.6 % and 5700 K / 23.2 %, both `antena`: e_q 56° / 68° mean) and by
the <0.5 m bin (target overfills the RealSense frame).

## Task 0.3: FoundationPose tracking drift, benchmark_v3 (`sim_zerog_inspection_test_v3`)

`fp_oshd.drift` (new `--exclude` option) on the committed v3 predictions:
`baselines/foundationpose/results/sim_zerog_inspection_test_v3/DRIFT_TRACK_ORACLE_INIT{,_excl}.{md,csv}`.

| t since registration [s] | samples | e_t mean [cm] | e_t med [cm] | e_q mean [°] | e_q med [°] | S mean | 5cm/5° | e_t mean w/o twin_000122 [cm] | S w/o |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0–1 | 3 340 | 10.45 | 1.07 | 13.30 | 2.09 | 0.291 | 0.801 | 8.94 | 0.281 |
| 1–2 | 3 047 | 13.88 | 1.07 | 15.08 | 2.10 | 0.348 | 0.761 | 11.72 | 0.334 |
| 2–5 | 8 791 | 14.35 | 1.04 | 14.94 | 1.87 | 0.369 | 0.817 | 12.16 | 0.350 |
| 5–10 | 14 501 | 17.33 | 0.98 | 15.92 | 1.89 | 0.426 | 0.816 | 11.95 | 0.365 |
| 10–20 | 29 000 | 26.41 | 0.95 | 14.43 | 1.78 | 0.478 | 0.832 | 13.45 | 0.355 |
| 20–30 | 28 464 | 37.86 | 0.96 | 13.36 | 1.89 | 0.560 | 0.825 | 14.08 | 0.339 |
| 30–60 | 18 026 | 59.07 | 1.05 | 14.43 | 2.03 | 0.767 | 0.807 | 20.24 | 0.411 |

(The medians w/o twin_000122 are unchanged to ±0.01 cm; full columns in `DRIFT_TRACK_ORACLE_INIT_excl.md`.)
Whole split: e_t 31.98 cm (median 0.99), e_q 14.4°, S 0.524, 5cm/5° 0.697, coverage 0.850 (= the paper
row); **without twin_000122: e_t 14.27 cm (median 0.98), e_q 13.8°, S 0.358, 5cm/5° 0.701.**
105 169 tracked samples in 168 tracks; the inspection runs are 40 s long, so the 30–60 s bin holds
only 30–40 s.

## Task 0.4: figures

Script: `scripts/ral_final/make_paper_figures.py` (copy at `work/make_paper_figures.py`, which is gitignored).
Outputs (PDF vector + PNG 300 dpi) in `-RAL-2026-OSH-Dataset/figures/` and `results/ral_final/figures/`:

| file | contents |
|---|---|
| `fig_overview.pdf` | 3x5: rows real (traj. 057, RealSense colour / registered depth / EVK4 / Mid-360 / mask), lab twin (twin_000005), orbital (hera_000937, ISS over Earth); columns RGB, depth, events (50 ms polarity image), LiDAR projected into the RGB camera (coloured by range; real uses the refined `oshd_isolate` extrinsic), target mask (real: v4 `isolated` `realsense_color_semantic`) |
| `fig_lighting.pdf` | `antena` (030, 023, 010, 026) and `antena_1_solar` (054, 057, 046, 050), four lamp settings each from 1.5–3.9 % to 92.6–95.5 % intensity, RealSense RGB + EVK4 events at the frame whose target is closest to the optical axis; shows the near-dark case (054: target invisible in RGB, visible in events) and lamp flare (010, 046) |
| `fig_range_drift.pdf` | (a) e_t and (b) e_q mean vs range bin on the satellite-mockup docking test subset for SPNv2 RGB, SPNv2 events, LiDAR ICP, FoundationPose (two panels instead of a dual axis); (c) FoundationPose tracking e_t vs time since registration on the v3 inspection test: median + IQR, mean, mean without twin_000122 (2 s bins, 0–36 s) |
| `fig_docking.pdf` | closed loop, docking_test_v3: top-down paths (relative to the target centre) and planar distance vs time with the commanded standoff, for an arm-held (hera2_000238 ep2) and a floating (hera2_001849 ep0) episode, all seven pipelines (teacher_face, fp_ppo, est_depth/fused/lidar/rgb/events); episodes picked automatically: teacher docks, about half the estimators do |

---

## Task 1.1: sim_3d orbital benchmark (benchmark_v3)

New sample lists (built with `oshd-bench sim-prepare`, committed under `results/sim/`):
`sim_3d_approach_test_v3` (RGB-D, 10 751 samples, every 10th frame, 186 trajectories),
`sim_3d_approach_test_v3_lidar` (10 790 scans, every 5th, 186 trajectories),
`sim_3d_orbit_test_v3` (every frame, 313 200 samples, 522 trajectories).

| method | split | coverage | e_t mean (cm) | e_t med (cm) | e_q sym mean (°) | e_q sym med (°) | S | ADD-S<0.1d | 5cm/5° sym | rate |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FoundationPose single-frame (oracle mask) | approach | 0.843 | 298.18 | 5.67 | 21.7 | 2.4 | 0.431 | 0.779 | 0.349 | 0.51 Hz |
| FoundationPose tracking (oracle-mask init) | orbit | 0.661 | 127.88 | 5.13 | 14.2 | 2.2 | 0.354 | 0.622 | 0.293 | 31.8 Hz |
| LiDAR ICP (oracle segmentation) | approach | 1.000 | 217.00 | 0.67 | 15.5 | 0.15 | 0.307 | 0.990 | 0.793 | 0.33 Hz |

S by target kind and background (Earth in view vs black sky; from the sim_manifest `scenario`):

| method | all | black | earth | cubesat | gateway | iss | satellite_mockup | usd (Toutatis, NEAR Shoemaker, BepiColombo MTM, Firefly) | venus_express |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FP single-frame, approach | 0.431 | 0.334 | 0.518 | 0.421 | 0.316 | 1.355 | 0.146 | 0.322 | 0.331 |
| FP tracking, orbit | 0.354 | 0.175 | 0.544 | 0.565 | 0.208 | 1.404 | 0.256 | 0.373 | 0.255 |
| LiDAR ICP, approach | 0.307 | 0.326 | 0.290 | 0.140 | 0.106 | 1.153 | 0.081 | 0.182 | 0.277 |

Full kind × background tables: `results/ral_final/T1_1_SIM3D_BREAKDOWN.md`
(script `scripts/ral_final/sim3d_breakdown.py`); per-method tables:
`baselines/foundationpose/results/sim_3d_{approach,orbit}_test_v3/RESULTS_*.md`,
`baselines/lidar_registration/results/sim_3d_approach_test_v3_lidar/RESULTS_ORACLE_SEG.md`.

Orbit drift (`fp_oshd.drift`, `DRIFT_TRACK_ORACLE_INIT.md`): 369 tracks (153 of the 522 trajectories
never show the target fully in view, so the tracker is never initialised; ISS coverage 3 %).

| t since registration (s) | samples | e_t mean (cm) | e_t med (cm) | e_q sym mean (°) | S | 5cm/5° |
|---|---:|---:|---:|---:|---:|---:|
| 0–1 | 7 380 | 38.86 | 5.30 | 11.65 | 0.226 | 0.448 |
| 1–2 | 7 374 | 48.92 | 5.36 | 11.74 | 0.233 | 0.445 |
| 2–5 | 22 005 | 51.65 | 5.24 | 11.74 | 0.237 | 0.440 |
| 5–10 | 36 263 | 77.39 | 5.11 | 12.63 | 0.267 | 0.437 |
| 10–20 | 70 377 | 120.50 | 4.99 | 14.41 | 0.354 | 0.447 |
| 20–30 | 63 519 | 210.81 | 5.24 | 16.20 | 0.473 | 0.441 |

Observations:
- The orbital means are dominated by the ISS (≈100 m truss, partial views at tens of metres):
  FP e_t median 8.4 m (approach), ICP 13.6 m with e_q med 0.6° (sliding along the truss). Without it,
  all three methods are at the cm level in median (cubesat FP 1.2 cm, ICP 0.1 cm).
- The Earth background hurts the RGB-D methods, not LiDAR: FP S 0.33 → 0.52 (single-frame) and
  0.18 → 0.54 (tracking), ICP 0.33 → 0.29. Largest effects: venus_express (FP 0.09 → 0.47), cubesat
  (0.21 → 0.63), satellite_mockup tracking (0.05 → 0.57).
- Tracking drift is a tail effect: the median stays at ~5 cm over 30 s while the mean grows 5×
  (tracks that lose the target never recover without re-registration).
- 1 689 approach frames (16 %) have no depth inside the target mask (beyond the depth range) and
  get no FP prediction.
- FP models above 100 k faces (ISS, Gateway, some USD assets) are decimated for FP only (quadric, Open3D,
  `--max-faces 100000`); the evaluation uses the full CAD.

## Task 1.2: learned detector → FoundationPose

Details: `results/ral_final/T1_2_DETECTOR_FP.md`. Class-agnostic Mask R-CNN (torchvision R50-FPN,
480×640), one model trained on docking + twin + real train lists (`baselines/detector/src/detector/lists.py`,
new; `train` / `predict` / `eval`).

| test split | frames | AP box50 | AP mask50 | AP mask75 | AP mask50:95 | mask IoU mean |
|---|---:|---:|---:|---:|---:|---:|
| sim_zerog docking | 13 769 | 0.997 | 0.950 | 0.931 | 0.884 | 0.909 |
| twin | 3 038 | 1.000 | 1.000 | 0.999 | 0.941 | 0.952 |
| real RealSense | 14 594 | 0.973 | 0.974 | 0.679 | 0.600 | 0.789 |

| split (FP stride) | mask | coverage | e_t mean (cm) | e_t med (cm) | e_q mean (°) | S | 5cm/5° |
|---|---|---:|---:|---:|---:|---:|---:|
| docking (2) | oracle, same 6 885 frames | 1.000 | 8.54 | 1.35 | 42.4 | 0.951 | 0.529 |
| docking (2) | **detected** | 0.966 | 7.18 | 1.26 | 40.5 | 0.860 | 0.532 |
| twin (1) | oracle | 1.000 | 6.15 | 0.70 | 21.8 | 0.481 | 0.795 |
| twin (1) | **detected** | 1.000 | 6.72 | 0.70 | 21.6 | 0.480 | 0.790 |
| real (3) | oracle (ORACLE_FULLCAD) | 0.805 | 10.22 | 9.35 | 21.8 | 0.444 | 0.089 |
| real (3) | **detected** (DET_FULLCAD) | 0.805 | 10.63 | 9.41 | 22.9 | 0.465 | 0.090 |

The detector costs almost nothing: on docking frames both settings predict (6 649), S 0.853 (oracle)
vs 0.860 (detected); the lower full-split mean of DET_MASK comes from 236 frames (3.4 %) whose detected
mask has no valid depth and get no prediction. The full-list paper row (every docking frame, oracle)
stays e_t 8.43 cm / S 0.944. Real AP mask75 drops at dim lamp settings (0.55–0.67 at 18–24 %, 0.99 at
67–84 %); real GT masks are CAD renders at the GT pose, so part of that gap is label error.

---

## Task 2.1: SPNv2 on the v4 `isolated` real test (background removed)

Details: `results/ral_final/T2_1_SPNV2_ISOLATED.md`. Same checkpoints as Table II, no retraining;
sample lists `results/real/real_{realsense_color,events}_test_v4iso` (the v3 lists with `variant: isolated`).

| checkpoint | input | raw v3 e_t (cm) | raw v3 S | isolated e_t (cm) | isolated e_q (°) | isolated S |
|---|---|---:|---:|---:|---:|---:|
| TWIN_RAND | RGB | 117.14 | 2.625 | **47.47** | 107.1 | **2.159** |
| TWIN_CAL | RGB | 127.47 | 2.894 | **81.34** | 129.4 | **2.750** |
| REAL | RGB | **21.71** | **0.944** | 38.60 | 44.9 | 1.020 |
| TWIN_EVENTS | events | 67.32 | 1.322 | **42.47** | 43.6 | **1.021** |
| TWIN_EVENTS_RAND | events | 64.08 | 1.282 | **43.32** | 41.4 | **0.986** |
| TWIN_CAL_EVENTS | events | 68.74 | 1.492 | **44.42** | 54.2 | **1.219** |
| REAL_EVENTS | events | **31.76** | **0.920** | 33.39 | 53.3 | 1.136 |
| TWIN (plain RGB) | RGB | 124.28 | 2.673 | not run: checkpoint only on Aman's machine (command in `T2_1_SPNV2_ISOLATED.md`) | | |

Removing the background closes most of the twin→real translation gap (RGB 117 → 47 cm, events
64–69 → 42–44 cm) and lowers S for every twin-trained model; rotation of twin RGB models stays at
110–130°. Real-trained models get worse (they use the lab background as context).

## Task 2.2: FoundationPose with disparity-bias-corrected depth

Details: `results/ral_final/T2_2_DEPTHFIX.md`. `fp_oshd.predict --depth-bias <isolated/isolate/corrections.json>`
applies `z = z_meas / (1 + b z_meas)` per trajectory (b ≈ 0.023–0.028 m⁻¹), oracle mask, full CAD,
every 9th real test frame. Matched comparison on the same 1 311 frames:

| depth | e_t mean (cm) | e_t med (cm) | e_q mean (°) | e_q med (°) | 5cm/5° | S |
|---|---:|---:|---:|---:|---:|---:|
| raw (ORACLE_FULLCAD) | 10.30 | 9.34 | 21.4 | 5.7 | 0.090 | 0.440 |
| corrected (ORACLE_FULLCAD_DEPTHFIX) | **6.94** | **4.46** | 26.0 | 5.8 | **0.323** | 0.501 |

The bias is the main cause of the ~10 cm real translation error (median halves, 5cm/5° ×3.6;
antena_1_solar 9.0 → 4.8 cm). S does not improve: it is driven by the `antena` rotation flips.

## Task 2.3: LiDAR ICP on real scans (v4 isolated)

Details: `results/ral_final/T2_3_REAL_ICP.md`. New list `results/real/real_lidar_test_v4iso`
(`scripts/ral_final/real_lidar_prepare.py`): 5 377 Mid-360 scans of the 16 test trajectories with ≥ 20
isolated target returns; GT from `T_world_lidar` at the median point time with the
`corrections["lidar"]` extrinsic of `oshd_isolate`.

| method | scans | e_t mean (cm) | e_t med (cm) | e_q mean (°) | e_q med (°) | S | ADD<0.1d | 5cm/5° | rate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ICP (ORACLE_SEG), all | 5 377 | 5.78 | 5.38 | 5.8 | 1.9 | 0.139 | 0.974 | 0.376 | 0.34 Hz |
| antena | 1 725 | 6.40 | 5.60 | 11.9 | 1.3 | 0.248 | 0.940 | 0.329 | |
| antena_1_solar | 3 652 | 5.48 | 5.28 | 3.0 | 2.2 | 0.088 | 0.990 | 0.398 | |

GT-accuracy caveat: the error is a near-constant offset in the LiDAR frame (mean (3.6, 1.3, −3.9) cm,
σ ≈ 2 cm per axis), and the median scan-to-CAD distance is 0.32 cm at the ICP pose vs 0.92 cm at the GT
pose (150 random scans). ICP fits the geometry better than the labels; the real LiDAR numbers are bounded
by the GT extrinsic / timing accuracy (few cm), not by ICP.

## Task 2.4: uncertainty-weighted late fusion in closed loop

Details: `results/ral_final/T2_4_LATE_FUSION.md`.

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

---

## Commands

All from `oshd_baselines/` on branch `exp/ricard-ral-final`; the queue scripts are in `work/ral_final/`
(gitignored, reproduced here). FP jobs run in `oshd-foundationpose:a1b694b-sm86` via
`baselines/foundationpose/docker/run.sh` (written `docker/run.sh` below; takes `flock work/gpu.lock`).

```bash
# 0.1 / 0.2 / 0.3 / 0.4
uv run --project ../osh-dataset python scripts/ral_final/dataset_stats.py <dir with manifest_v3.json + sim_manifest_v3.json> results/ral_final/T0_1_DATASET_STATS.md
uv run --project bench python scripts/ral_final/real_breakdown.py results/ral_final/manifest_v3.json results/ral_final/T0_2_REAL_BREAKDOWN.md
(cd baselines/foundationpose && .venv/bin/python -m fp_oshd.drift --run-dir ../../results/sim/sim_zerog_inspection_test_v3 \
   --pred results/sim_zerog_inspection_test_v3/predictions_TRACK_ORACLE_INIT.parquet --exclude trajectory_twin_000122 --name _excl)
uv run --project bench --with matplotlib python scripts/ral_final/make_paper_figures.py ...   # args in the script docstring
# 1.1
docker/run.sh python -m fp_oshd.predict_sim --run-dir ../../results/sim/sim_3d_approach_test_v3 --setting ORACLE_MASK --max-faces 100000 --resume
docker/run.sh python -m fp_oshd.predict_track --run-dir ../../results/sim/sim_3d_orbit_test_v3 --setting TRACK_ORACLE_INIT --max-faces 100000 --resume
(cd baselines/lidar_registration && taskset -c 20-31 uv run lidar-sim-icp --run-dir ../../results/sim/sim_3d_approach_test_v3_lidar --setting ORACLE_SEG --workers 4)
uv run --project bench python scripts/ral_final/sim3d_breakdown.py results/ral_final/sim_manifest_v3.json results/ral_final/T1_1_SIM3D_BREAKDOWN.md
# 1.2
(cd baselines/detector && uv run python -m detector.lists train --out weights/lists/SIM_TWIN_REAL.pt --iters 8000 --workers 6 \
   --list ../../results/sim/sim_zerog_docking_train_v3:2 --list ../../results/sim/twin_train_v3:2 --list ../../results/real/real_realsense_color_train_v3:5)
(cd baselines/detector && uv run python -m detector.lists predict --ckpt weights/lists/SIM_TWIN_REAL.pt --run-dir ../../results/<list>;
 ... eval --run-dir ../../results/<list> --det results/<list>/detections_SIM_TWIN_REAL.parquet --manifest ../../results/ral_final/manifest_v3.json)
docker/run.sh python -m fp_oshd.predict_sim --run-dir ../../results/sim/<twin_test_v3|sim_zerog_docking_test_v3> --setting DET_MASK \
   --stride <1|2> --detections ../detector/results/<list>/detections_SIM_TWIN_REAL.parquet
OSHD_BENCH_RESULTS=$PWD/work/fp_real_v3 docker/run.sh python -m fp_oshd.predict --setting DET_FULLCAD --detector maskrcnn \
   --det-setting DET --cad full --methods foundationpose --stride 3
# 2.1 (for each checkpoint: twin_rand twin_cal real twin_events twin_events_rand twin_cal_events real_events)
SPNV2_WORK=$PWD/work/spnv2/OSHDataset--oshd OSH_DATASET_ROOT=~/.cache/oshd/OSHDataset--oshd/isolated \
   uv run --project baselines/spnv2 spnv2-list predict --exp <ckpt> --run-dir results/real/real_<realsense_color|events>_test_v4iso
# 2.2
OSHD_BENCH_RESULTS=$PWD/work/fp_real_v3 docker/run.sh python -m fp_oshd.predict --setting ORACLE_FULLCAD_DEPTHFIX --detector oracle --det-setting GT --cad full \
   --methods foundationpose --stride 9 --depth-bias ~/.cache/oshd/OSHDataset--oshd/isolated/isolate/corrections.json --resume
# 2.3
../osh_dataset_pipeline/real/isolate/.venv/bin/python scripts/ral_final/real_lidar_prepare.py ~/.cache/oshd/OSHDataset--oshd/isolated results/real/real_lidar_test_v4iso
(cd baselines/lidar_registration && OSH_DATASET_ROOT=~/.cache/oshd/OSHDataset--oshd/isolated taskset -c 20-31 \
   uv run lidar-sim-icp --run-dir ../../results/real/real_lidar_test_v4iso --setting ORACLE_SEG --workers 4)
# every prediction file is then scored with
uv run --project bench oshd-bench sim-eval --run-dir <list dir> --pred <predictions_*.parquet>
```

## Runtimes (hera, RTX 3090 shared between jobs)

| job | wall |
|---|---:|
| SPNv2 isolated, per checkpoint | 16–27 min (TWIN_CAL 7.7 h during a CPU-contention / OOM period) |
| FP depth-fix, 1 622 real frames (stride 9) | 4 634 s |
| real LiDAR ICP, 5 377 scans, 4 workers | 4 366 s |
| sim_3d LiDAR ICP, 10 790 scans, 4 workers | 7 803 s |
| FP sim_3d approach, 10 751 frames | 16 320 s (+ 7 105 s for a first run that crashed after ~1 000 frames; resumed) |
| FP sim_3d orbit tracking, 313 200 frames | 14 023 s + 5 546 s (fd-limit crash at trajectory ~300, resumed) |
| Mask R-CNN training, 8 000 it | 5 302 s (final run; a first run was OOM-killed after 7 h) |
| FP DET_MASK twin / docking / real DET_FULLCAD | ≈1.8 h / 5.5 h / 9 514 s |
| late-fusion closed loop, 182 episodes | ≈ 29.5 h (1 worker for ≈ 18 h, then 3 workers for 11 h) |

## Code changes (branch `exp/ricard-ral-final`)

- `baselines/foundationpose/fp_oshd/`: `predict.py` `--depth-bias`, `--resume`, `--save-every`,
  `sample_stride` metadata; `predict_sim.py` `--detections` (top-1 RLE mask), `--max-faces` (decimation),
  guard for upstream `register()` early returns (counted as no prediction); `predict_track.py`
  `--max-faces`, fd limit raised; `drift.py` `--exclude`, `--name`.
- `bench/src/oshd_bench/sensors.py`: `depth_in_camera(..., disparity_bias=)`.
- `baselines/detector/src/detector/lists.py`: list-based Mask R-CNN train / predict / eval.
- `baselines/docking_policies/src/oshd_policies/`: `server.py` estimator policy with several students
  (late fusion), `modular.py` `StaticTargetFilter.update(..., predict=False)` for sequential updates.
- `scripts/ral_final/`: `dataset_stats.py`, `real_breakdown.py`, `real_lidar_prepare.py`,
  `sim3d_breakdown.py`, `make_paper_figures.py`.
