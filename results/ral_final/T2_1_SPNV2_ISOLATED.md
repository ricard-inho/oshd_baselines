# Task 2.1: SPNv2 on the benchmark_v4 `isolated` real test (background removed)

Same checkpoints as the benchmark_v3 Table II rows, evaluated without retraining on the v4 isolated
real test (`results/real/real_{realsense_color,events}_test_v4iso`: the v3 sample lists with
`variant: isolated`; same rows, timestamps and calibration, only the background is masked out).
Paper rows (means, rotation up to the measured symmetries), raw v3 vs isolated v4:

| checkpoint (train domain) | input | raw v3 e_t (cm) | raw v3 e_q (°) | raw v3 S | isolated e_t (cm) | isolated e_q (°) | isolated S |
|---|---|---:|---:|---:|---:|---:|---:|
| TWIN_RAND (twin, randomised appearance) | RGB | 117.14 | 109.9 | 2.625 | **47.47** | 107.1 | **2.159** |
| TWIN_CAL (calibrated twin) | RGB | 127.47 | 121.6 | 2.894 | **81.34** | 129.4 | **2.750** |
| REAL (real train) | RGB | **21.71** | 46.2 | **0.944** | 38.60 | 44.9 | 1.020 |
| TWIN_EVENTS | events | 67.32 | 52.3 | 1.322 | **42.47** | 43.6 | **1.021** |
| TWIN_EVENTS_RAND | events | 64.08 | 51.0 | 1.282 | **43.32** | 41.4 | **0.986** |
| TWIN_CAL_EVENTS | events | 68.74 | 61.6 | 1.492 | **44.42** | 54.2 | **1.219** |
| REAL_EVENTS (real train) | events | **31.76** | 41.6 | **0.920** | 33.39 | 53.3 | 1.136 |
| TWIN (twin, plain RGB) | RGB | 124.28 | 110.1 | 2.673 | not run (checkpoint not on hera) | | |

Reading:
- Removing the lab background closes a large part of the twin→real translation gap (RGB: 117 → 47 cm
  for TWIN_RAND; events: 64–69 → 42–44 cm) and lowers S for every twin-trained checkpoint. The
  background is a major part of the sim-to-real gap for the twin models.
- Rotation for twin-trained RGB models stays ~110–130°, i.e. orientation transfer is not fixed by
  isolation (texture/appearance of the target itself still differs).
- Real-trained models get worse on isolated input (RGB 21.7 → 38.6 cm, events S 0.92 → 1.14): they
  were trained with the background and use it as context — a train/test distribution shift.

Missing row: `TWIN` (plain RGB twin) — checkpoint lives on Aman's machine. To run it:
`SPNV2_WORK=<dir containing runs/twin> OSH_DATASET_ROOT=~/.cache/oshd/OSHDataset--oshd/isolated
uv run --project baselines/spnv2 spnv2-list predict --exp twin --run-dir results/real/real_realsense_color_test_v4iso`
then `uv run --project bench oshd-bench sim-eval --run-dir results/real/real_realsense_color_test_v4iso
--pred baselines/spnv2/results/real_realsense_color_test_v4iso/predictions_TWIN.parquet`
(same as the loop in `work/ral_final/run_iso_spnv2.sh`).

Wall times (RTX 3090, sharing the GPU): 967–1627 s per checkpoint; TWIN_CAL 27600 s (ran during the
period of heavy CPU contention / OOM, not representative).
Tables: `baselines/spnv2/results/real_{realsense_color,events}_test_v4iso/RESULTS_*.md`.
