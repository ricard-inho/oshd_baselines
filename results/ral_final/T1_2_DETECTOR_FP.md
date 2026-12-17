# Task 1.2: learned detector → FoundationPose

Detector: class-agnostic Mask R-CNN (torchvision R50-FPN, 480×640 input), one model `SIM_TWIN_REAL`
trained 8000 iterations on the union of the sim_zerog docking, twin and real RealSense train lists
(`baselines/detector/src/detector/lists.py`; masks: simulator `target` class for sim/twin, CAD rendered
at the GT pose for real). Top-1 detection per frame. Training: 5302 s logged for the final 8000-iteration run on the RTX 3090.

## Detector metrics (benchmark_v3 test)

AP = top-1 detection per frame, VOC all-point; mask IoU mean counts a miss as 0.

| test split | frames | AP box50 | AP mask50 | AP mask75 | AP mask50:95 | mask IoU mean |
|---|---:|---:|---:|---:|---:|---:|
| sim_zerog docking | 13769 | 0.997 | 0.950 | 0.931 | 0.884 | 0.909 |
| twin | 3038 | 1.000 | 1.000 | 0.999 | 0.941 | 0.952 |
| real RealSense | 14594 | 0.973 | 0.974 | 0.679 | 0.600 | 0.789 |

Real, by lighting: AP mask75 0.99 at 5050 K / 67 % and 5400 K / 84 %, 0.55–0.67 at the dim settings
(18–24 %); the real GT masks are CAD renders at the GT pose, so part of the AP75 gap is label error.
Full tables: `baselines/detector/results/<split>/DET_RESULTS_SIM_TWIN_REAL.md`.

## FoundationPose with detected vs oracle masks

| test split (FP stride) | setting | coverage | e_t mean (cm) | e_t med (cm) | e_q sym mean (°) | S | 5cm/5° sym |
|---|---|---:|---:|---:|---:|---:|---:|
| docking (2), 6885 frames | ORACLE_MASK (same frames) | 1.000 | 8.54 | 1.35 | 42.4 | 0.951 | 0.529 |
| | DET_MASK | 0.966 | 7.18 | 1.26 | 40.5 | 0.860 | 0.532 |
| | both predicted (6649) | | | | | 0.853 → 0.860 | |
| twin (1), 3038 frames | ORACLE_MASK | 1.000 | 6.15 | 0.70 | 21.8 | 0.481 | 0.795 |
| | DET_MASK | 1.000 | 6.72 | 0.70 | 21.6 | 0.480 | 0.790 |
| real (3), 4865 frames | ORACLE_FULLCAD | 0.805 | 10.22 | 9.35 | 21.8 | 0.444 | 0.089 |
| | DET_FULLCAD | 0.805 | 10.63 | 9.41 | 22.9 | 0.465 | 0.090 |

(The full-list docking ORACLE_MASK row of the paper, every frame: e_t 8.43 cm, S 0.944.)

Reading: replacing the oracle mask by the learned detector costs almost nothing. On the docking split the
236 frames (3.4 %) where the detected mask contains no valid depth get no prediction, which removes some
hard close-range frames (hence the lower mean); on the frames both settings predict, S is equal
(0.853 vs 0.860). On real the difference is +0.02 S (antena_1_solar 0.222 → 0.260, antena 1.224 → 1.189);
the real error is dominated by the depth bias (Task 2.2), not by segmentation.

Runtimes (RTX 3090, sharing the GPU): twin 3038 frames ≈ 1.7 h, docking 6885 frames ≈ 5.5 h,
real 4865 frames 9514 s.
