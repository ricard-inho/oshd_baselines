# Remote results summary: final experiments, diagnostics and figures (RA-L 2026)

Run on `hera` (1x RTX 3090 24 GB, 32 CPU threads, 125 GB RAM), 2026-12-16, from `experiments_prompt.md`.
Branch **`exp/ricard-ral-final`** of `oshd_baselines` (base `main` @ `325bfef`). Other repos untouched:
`osh-dataset` `da84d4e` (oshd 1.3.0, used for v4 downloads), `osh_dataset_pipeline` `228fa04`
(`oshd_isolate`, used read-only for the real LiDAR ground truth), `space_robotics_bench`
`feat/inspection-datasets` `8fd5d04`. Nothing was committed to `-RAL-2026-OSH-Dataset`: the figures
were written to its `figures/` folder (uncommitted) and copied to `results/ral_final/figures/` here.

Every pose number below is scored by `oshd-bench sim-eval` (means over predicted samples; e_q and S
up to the measured symmetries), unless marked otherwise.

<!-- STATUS -->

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

<!-- P1P2 -->
