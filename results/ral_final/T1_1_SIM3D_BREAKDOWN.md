# Task 1.1: sim_3d orbital benchmark by target kind and illumination

benchmark_v3 sim_3d test split. Means over predicted samples; e_q / S / 5cm/5° use the symmetry-aware (`_sym`) columns; ADD-S<0.1d and 5cm/5° are fractions of all samples (a missing prediction counts as a failure). Background = Earth in the field of view (`earth`) or black sky (`black`), from the sim_manifest `scenario`. Aggregated with `oshd_bench.sim.summary`.

## S (SPEED, sym) by target kind × background

| method | all | black | earth | cubesat / black | cubesat / earth | gateway / black | gateway / earth | iss / black | iss / earth | satellite_mockup / black | satellite_mockup / earth | usd / black | usd / earth | venus_express / black | venus_express / earth |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FoundationPose RGB-D single-frame, approach (ORACLE_MASK) | 0.431 | 0.334 | 0.518 | 0.209 | 0.632 | 0.212 | 0.413 | 1.471 | 1.211 | 0.074 | 0.216 | 0.205 | 0.371 | 0.093 | 0.473 |
| LiDAR ICP, approach (ORACLE_SEG) | 0.307 | 0.326 | 0.290 | 0.151 | 0.129 | 0.091 | 0.121 | 1.293 | 1.006 | 0.081 | 0.080 | 0.073 | 0.224 | 0.173 | 0.339 |

## FoundationPose RGB-D single-frame, approach (ORACLE_MASK)

`baselines/foundationpose/results/sim_3d_approach_test_v3/per_sample_ORACLE_MASK.parquet`

| group | samples | traj. | coverage | e_t mean (cm) | e_t med (cm) | e_q mean (°) | e_q med (°) | S | ADD-S<0.1d | 5cm/5° |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| all | 10751 | 186 | 0.843 | 298.18 | 5.67 | 21.7 | 2.4 | 0.431 | 0.779 | 0.349 |
| bg=black | 5055 | 87 | 0.843 | 406.93 | 3.88 | 15.8 | 1.8 | 0.334 | 0.778 | 0.440 |
| bg=earth | 5696 | 99 | 0.843 | 201.61 | 7.57 | 26.8 | 3.2 | 0.518 | 0.779 | 0.269 |
| kind=cubesat | 3101 | 54 | 0.839 | 6.16 | 1.20 | 22.5 | 2.3 | 0.421 | 0.811 | 0.581 |
| kind=gateway | 1754 | 30 | 0.925 | 155.92 | 44.40 | 15.6 | 2.0 | 0.316 | 0.879 | 0.003 |
| kind=iss | 1735 | 30 | 0.595 | 2300.93 | 839.07 | 62.9 | 14.9 | 1.355 | 0.374 | 0.000 |
| kind=satellite_mockup | 2138 | 36 | 0.888 | 7.95 | 2.57 | 7.1 | 1.9 | 0.146 | 0.843 | 0.632 |
| kind=usd | 605 | 12 | 0.812 | 43.80 | 6.01 | 17.2 | 1.9 | 0.322 | 0.785 | 0.332 |
| kind=venus_express | 1418 | 24 | 0.998 | 15.54 | 7.16 | 18.0 | 2.7 | 0.331 | 0.981 | 0.279 |
| range=[1.0, 2.0) | 861 | 29 | 0.878 | 6.24 | 0.97 | 17.4 | 2.1 | 0.339 | 0.841 | 0.653 |
| range=[2.0, inf) | 9890 | 185 | 0.840 | 324.75 | 6.91 | 22.1 | 2.5 | 0.440 | 0.773 | 0.323 |
| cubesat / black | 1531 | 27 | 0.848 | 5.13 | 0.88 | 10.7 | 1.7 | 0.209 | 0.826 | 0.700 |
| cubesat / earth | 1570 | 27 | 0.831 | 7.19 | 1.55 | 34.3 | 3.6 | 0.632 | 0.796 | 0.464 |
| gateway / black | 866 | 15 | 0.905 | 113.24 | 39.20 | 10.4 | 1.5 | 0.212 | 0.868 | 0.007 |
| gateway / earth | 888 | 15 | 0.944 | 195.85 | 50.95 | 20.5 | 2.9 | 0.413 | 0.889 | 0.000 |
| iss / black | 885 | 15 | 0.645 | 2851.51 | 873.15 | 66.6 | 21.3 | 1.471 | 0.379 | 0.000 |
| iss / earth | 850 | 15 | 0.542 | 1618.98 | 740.90 | 58.4 | 13.6 | 1.211 | 0.369 | 0.000 |
| satellite_mockup / black | 1064 | 18 | 0.877 | 4.16 | 2.19 | 3.6 | 1.5 | 0.074 | 0.859 | 0.744 |
| satellite_mockup / earth | 1074 | 18 | 0.899 | 11.60 | 3.25 | 10.5 | 2.6 | 0.216 | 0.827 | 0.520 |
| usd / black | 177 | 3 | 0.814 | 4.82 | 1.41 | 10.8 | 1.9 | 0.205 | 0.802 | 0.650 |
| usd / earth | 428 | 9 | 0.811 | 59.98 | 9.95 | 19.9 | 1.9 | 0.371 | 0.778 | 0.201 |
| venus_express / black | 532 | 9 | 0.998 | 11.51 | 5.24 | 4.7 | 1.8 | 0.093 | 0.989 | 0.451 |
| venus_express / earth | 886 | 15 | 0.998 | 17.96 | 8.48 | 26.0 | 3.4 | 0.473 | 0.976 | 0.176 |

## LiDAR ICP, approach (ORACLE_SEG)

`baselines/lidar_registration/results/sim_3d_approach_test_v3_lidar/per_sample_ORACLE_SEG.parquet`

| group | samples | traj. | coverage | e_t mean (cm) | e_t med (cm) | e_q mean (°) | e_q med (°) | S | ADD-S<0.1d | 5cm/5° |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| all | 10790 | 186 | 1.000 | 217.00 | 0.67 | 15.5 | 0.1 | 0.307 | 0.990 | 0.793 |
| bg=black | 5078 | 87 | 1.000 | 244.36 | 0.63 | 16.5 | 0.2 | 0.326 | 0.993 | 0.781 |
| bg=earth | 5712 | 99 | 1.000 | 192.67 | 0.69 | 14.6 | 0.1 | 0.290 | 0.987 | 0.804 |
| kind=cubesat | 3105 | 54 | 1.000 | 0.99 | 0.10 | 7.8 | 0.2 | 0.140 | 0.997 | 0.897 |
| kind=gateway | 1763 | 30 | 1.000 | 49.07 | 1.43 | 5.4 | 0.1 | 0.106 | 0.991 | 0.934 |
| kind=iss | 1739 | 30 | 1.000 | 1256.87 | 1357.84 | 57.8 | 0.6 | 1.153 | 0.976 | 0.314 |
| kind=satellite_mockup | 2133 | 36 | 1.000 | 14.39 | 0.43 | 2.4 | 0.2 | 0.081 | 0.980 | 0.839 |
| kind=usd | 624 | 12 | 1.000 | 26.64 | 0.73 | 9.9 | 0.2 | 0.182 | 0.997 | 0.857 |
| kind=venus_express | 1426 | 24 | 1.000 | 13.21 | 0.71 | 15.1 | 0.2 | 0.277 | 0.998 | 0.884 |
| range=[1.0, 2.0) | 872 | 29 | 1.000 | 0.73 | 0.08 | 6.7 | 0.1 | 0.121 | 0.999 | 0.915 |
| range=[2.0, inf) | 9918 | 185 | 1.000 | 236.01 | 0.79 | 16.3 | 0.1 | 0.323 | 0.989 | 0.783 |
| cubesat / black | 1553 | 27 | 1.000 | 0.83 | 0.10 | 8.5 | 0.2 | 0.151 | 0.997 | 0.903 |
| cubesat / earth | 1552 | 27 | 1.000 | 1.14 | 0.10 | 7.2 | 0.2 | 0.129 | 0.997 | 0.890 |
| gateway / black | 873 | 15 | 1.000 | 51.80 | 1.54 | 4.5 | 0.1 | 0.091 | 0.990 | 0.943 |
| gateway / earth | 890 | 15 | 1.000 | 46.38 | 1.37 | 6.3 | 0.1 | 0.121 | 0.993 | 0.925 |
| iss / black | 890 | 15 | 1.000 | 1319.58 | 1475.02 | 65.6 | 1.7 | 1.293 | 0.988 | 0.254 |
| iss / earth | 849 | 15 | 1.000 | 1191.12 | 7.89 | 49.7 | 0.1 | 1.006 | 0.965 | 0.377 |
| satellite_mockup / black | 1058 | 18 | 1.000 | 12.57 | 0.45 | 2.4 | 0.2 | 0.081 | 0.993 | 0.814 |
| satellite_mockup / earth | 1075 | 18 | 1.000 | 16.18 | 0.41 | 2.5 | 0.1 | 0.080 | 0.967 | 0.863 |
| usd / black | 172 | 3 | 1.000 | 1.31 | 0.17 | 4.0 | 0.3 | 0.073 | 1.000 | 0.971 |
| usd / earth | 452 | 9 | 1.000 | 36.28 | 0.87 | 12.1 | 0.2 | 0.224 | 0.996 | 0.814 |
| venus_express / black | 532 | 9 | 1.000 | 12.06 | 0.73 | 9.3 | 0.2 | 0.173 | 0.994 | 0.919 |
| venus_express / earth | 894 | 15 | 1.000 | 13.90 | 0.70 | 18.6 | 0.2 | 0.339 | 1.000 | 0.862 |
