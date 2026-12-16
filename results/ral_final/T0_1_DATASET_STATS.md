# Task 0.1: dataset statistics (benchmark_v3, Hub c8e5ca0)

Real trajectories in benchmark_v3: 92

Duration = span of all locally available sensor streams (mocap, RealSense colour/depth, EVK4, LiDAR) of each recording; `mocap` column = mocap span only. Counts are from `manifest.json`.

| group | traj. | duration | mocap span | RealSense RGB | RealSense depth | Blackfly/Firefly | EVK4 events | LiDAR scans |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| all real (v3) | 92 | 64.8 min (3888 s) | 62.6 min | 108,834 | 79,113 | 154,198 | 20,729,619,514 | 64,713 |
| 007–009 (cubesat) | 3 | 2.0 min (123 s) | 2.0 min | 1,192 | 1,812 | 4,897 | 262,274,053 | 1,167 |
| 010–039 (antena) | 30 | 20.9 min (1251 s) | 20.8 min | 33,200 | 24,313 | 49,379 | 6,665,405,199 | 38,869 |
| 040–098 (antena_1_solar) | 59 | 41.9 min (2514 s) | 39.7 min | 74,442 | 52,988 | 99,922 | 13,801,940,262 | 24,677 |
| split train | 75 | 53.1 min (3186 s) | 50.9 min | 89,281 | 66,013 | 126,248 | 16,431,128,340 | 58,251 |
| split test | 17 | 11.7 min (702 s) | 11.7 min | 19,553 | 13,100 | 27,950 | 4,298,491,174 | 6,462 |

## Real lighting settings

| target | colour temp. [K] | intensity [%] | split | traj. | duration [s] | trajectories |
|---|---:|---:|---|---:|---:|---|
| antena | 2750 | 80.2 | train | 3 | 125 | 010, 011, 012 |
| antena | 2900 | 30.5 | train | 2 | 82 | 020, 021 |
| antena | 3050 | 92.6 | test | 3 | 123 | 026, 027, 028 |
| antena | 3350 | 51.7 | train | 1 | 41 | 039 |
| antena | 3450 | 31.4 | train | 1 | 41 | 037 |
| antena | 3550 | 77 | train | 1 | 41 | 022 |
| antena | 4600 | 22.5 | train | 1 | 41 | 016 |
| antena | 4900 | 17.8 | train | 1 | 41 | 038 |
| antena | 5300 | 37.4 | train | 3 | 125 | 017, 018, 019 |
| antena | 5500 | 6.5 | train | 4 | 166 | 033, 034, 035, 036 |
| antena | 5700 | 23.2 | test | 3 | 128 | 023, 024, 025 |
| antena | 6200 | 1.5 | train | 3 | 123 | 030, 031, 032 |
| antena | 6200 | 9.0 | train | 1 | 41 | 029 |
| antena | 6500 | 4 | train | 3 | 134 | 013, 014, 015 |
| antena_1_solar | 2950 | 95.5 | train | 1 | 41 | 050 |
| antena_1_solar | 3000 | 11.7 | train | 6 | 247 | 072, 073, 074, 075, 076, 077 |
| antena_1_solar | 3350 | 32.2 | train | 5 | 205 | 078, 079, 080, 081, 082 |
| antena_1_solar | 3700 | 23.9 | test | 5 | 206 | 057, 058, 059, 060, 061 |
| antena_1_solar | 3700 | 30 | train | 7 | 291 | 092, 093, 094, 095, 096, 097, 098 |
| antena_1_solar | 4000 | 13 | train | 4 | 164 | 083, 084, 085, 086 |
| antena_1_solar | 4450 | 3.9 | train | 3 | 123 | 054, 055, 056 |
| antena_1_solar | 4450 | 18.4 | test | 2 | 82 | 052, 053 |
| antena_1_solar | 4650 | 48.8 | train | 1 | 41 | 051 |
| antena_1_solar | 4750 | 90.7 | train | 1 | 41 | 049 |
| antena_1_solar | 5050 | 15.4 | train | 4 | 164 | 063, 064, 065, 066 |
| antena_1_solar | 5050 | 67.3 | test | 1 | 41 | 062 |
| antena_1_solar | 5300 | 5.7 | train | 3 | 210 | 043, 044, 045 |
| antena_1_solar | 5300 | 37.4 | train | 3 | 123 | 040, 041, 042 |
| antena_1_solar | 5400 | 84.3 | test | 2 | 82 | 046, 047 |
| antena_1_solar | 6050 | 22.9 | train | 1 | 41 | 048 |
| antena_1_solar | 6100 | 90 | train | 5 | 205 | 087, 088, 089, 090, 091 |
| antena_1_solar | 6500 | 14.4 | train | 5 | 207 | 067, 068, 069, 070, 071 |
| cubesat | None | None | test | 1 | 41 | 009 |
| cubesat | None | None | train | 2 | 82 | 007, 008 |

Distinct lighting settings (colour temp., intensity) per mockup:

- antena: 14 settings: [(2750, 80.2), (2900, 30.5), (3050, 92.6), (3350, 51.7), (3450, 31.4), (3550, 77), (4600, 22.5), (4900, 17.8), (5300, 37.4), (5500, 6.5), (5700, 23.2), (6200, 1.5), (6200, 9.0), (6500, 4)]
- antena_1_solar: 18 settings: [(2950, 95.5), (3000, 11.7), (3350, 32.2), (3700, 23.9), (3700, 30), (4000, 13), (4450, 3.9), (4450, 18.4), (4650, 48.8), (4750, 90.7), (5050, 15.4), (5050, 67.3), (5300, 5.7), (5300, 37.4), (5400, 84.3), (6050, 22.9), (6100, 90), (6500, 14.4)]
- cubesat: 1 settings: [(None, None)]

## Simulated trajectories (sim_manifest.json, benchmark_v3)

Simulated trajectories in benchmark_v3: 6613

| group | traj. | duration [h] | rgb frames | depth | semantic | events | LiDAR scans | IMU | mocap | policy steps |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| all sim | 6613 | 61.46 | 4,425,400 | 4,425,400 | 4,425,400 | 85,516,170,977 | 2,212,700 | 26,552,400 | 113,625,600 | 2,219,313 |
| sim_3d | 4325 | 36.04 | 2,595,000 | 2,595,000 | 2,595,000 | 48,035,419,360 | 1,297,500 | 15,570,000 | 62,280,000 | 1,301,825 |
| sim_zerog | 2288 | 25.42 | 1,830,400 | 1,830,400 | 1,830,400 | 37,480,751,617 | 915,200 | 10,982,400 | 51,345,600 | 917,488 |
| sim_zerog twins | 200 | 2.22 | 160,000 | 160,000 | 160,000 | 1,789,894,242 | 80,000 | 960,000 | 3,840,000 | 80,200 |

<details><summary>Per real trajectory</summary>

| traj | split | mockup | K | % | duration [s] | mocap [s] | rgb | depth | events | lidar | local modalities |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| trajectory_007 | train | cubesat | None | None | 40.9 | 40.9 | 297 | 593 | 24,151,820 | 409 | events,mocap,realsense_color,realsense_depth |
| trajectory_008 | train | cubesat | None | None | 40.9 | 40.9 | 302 | 609 | 126,755,280 | 391 | events,mocap,realsense_color,realsense_depth |
| trajectory_009 | test | cubesat | None | None | 40.9 | 40.9 | 593 | 610 | 111,366,953 | 367 | events,mocap,realsense_color,realsense_depth |
| trajectory_010 | train | antena | 2750 | 80.2 | 40.9 | 40.8 | 1218 | 568 | 486,453,454 | 4218 | events,mocap,realsense_color,realsense_depth |
| trajectory_011 | train | antena | 2750 | 80.2 | 40.9 | 40.9 | 962 | 959 | 156,272,366 | 4184 | events,mocap,realsense_color,realsense_depth |
| trajectory_012 | train | antena | 2750 | 80.2 | 43.1 | 43.1 | 987 | 995 | 93,737,710 | 4446 | events,mocap,realsense_color,realsense_depth |
| trajectory_013 | train | antena | 6500 | 4 | 52.3 | 52.3 | 1218 | 1328 | 67,452,409 | 5458 | events,mocap,realsense_color,realsense_depth |
| trajectory_014 | train | antena | 6500 | 4 | 40.9 | 40.9 | 998 | 1032 | 34,068,143 | 4200 | events,mocap,realsense_color,realsense_depth |
| trajectory_015 | train | antena | 6500 | 4 | 40.9 | 40.9 | 1031 | 1075 | 42,689,049 | 4209 | events,mocap,realsense_color,realsense_depth |
| trajectory_016 | train | antena | 4600 | 22.5 | 40.9 | 40.9 | 1212 | 820 | 480,019,395 | 4179 | events,mocap,realsense_color,realsense_depth |
| trajectory_017 | train | antena | 5300 | 37.4 | 43.3 | 43.3 | 1191 | 596 | 390,671,823 | 433 | events,mocap,realsense_color,realsense_depth |
| trajectory_018 | train | antena | 5300 | 37.4 | 40.8 | 40.8 | 1141 | 405 | 81,342,941 | 408 | events,mocap,realsense_color,realsense_depth |
| trajectory_019 | train | antena | 5300 | 37.4 | 40.9 | 40.9 | 1082 | 245 | 167,188,586 | 222 | events,mocap,realsense_color,realsense_depth |
| trajectory_020 | train | antena | 2900 | 30.5 | 40.7 | 40.7 | 1053 | 1044 | 77,744,376 | 237 | events,mocap,realsense_color,realsense_depth |
| trajectory_021 | train | antena | 2900 | 30.5 | 40.8 | 40.8 | 1092 | 515 | 368,643,002 | 408 | events,mocap,realsense_color,realsense_depth |
| trajectory_022 | train | antena | 3550 | 77 | 40.9 | 40.9 | 1010 | 717 | 481,431,494 | 409 | events,mocap,realsense_color,realsense_depth |
| trajectory_023 | test | antena | 5700 | 23.2 | 40.8 | 40.8 | 1081 | 770 | 306,035,756 | 268 | events,mocap,realsense_color,realsense_depth |
| trajectory_024 | test | antena | 5700 | 23.2 | 46.2 | 46.2 | 1202 | 959 | 270,454,616 | 299 | events,mocap,realsense_color,realsense_depth |
| trajectory_025 | test | antena | 5700 | 23.2 | 40.9 | 40.8 | 1111 | 1044 | 227,690,537 | 409 | events,mocap,realsense_color,realsense_depth |
| trajectory_026 | test | antena | 3050 | 92.6 | 40.9 | 40.9 | 1102 | 68 | 464,337,872 | 409 | events,mocap,realsense_color,realsense_depth |
| trajectory_027 | test | antena | 3050 | 92.6 | 40.9 | 40.9 | 1103 | 641 | 259,661,915 | 302 | events,mocap,realsense_color,realsense_depth |
| trajectory_028 | test | antena | 3050 | 92.6 | 40.9 | 40.9 | 1116 | 86 | 371,430,694 | 317 | events,mocap,realsense_color,realsense_depth |
| trajectory_029 | train | antena | 6200 | 9.0 | 40.9 | 40.9 | 1117 | 585 | 220,011,885 | 327 | events,mocap,realsense_color,realsense_depth |
| trajectory_030 | train | antena | 6200 | 1.5 | 40.9 | 40.9 | 1080 | 1049 | 140,167,170 | 409 | events,mocap,realsense_color,realsense_depth |
| trajectory_031 | train | antena | 6200 | 1.5 | 40.9 | 40.9 | 1043 | 867 | 209,121,215 | 409 | events,mocap,realsense_color,realsense_depth |
| trajectory_032 | train | antena | 6200 | 1.5 | 40.9 | 40.9 | 1112 | 1088 | 91,589,114 | 254 | events,mocap,realsense_color,realsense_depth |
| trajectory_033 | train | antena | 5500 | 6.5 | 40.9 | 40.9 | 1141 | 1162 | 73,849,269 | 270 | events,mocap,realsense_color,realsense_depth |
| trajectory_034 | train | antena | 5500 | 6.5 | 43.0 | 43.0 | 1148 | 1172 | 86,192,391 | 389 | events,mocap,realsense_color,realsense_depth |
| trajectory_035 | train | antena | 5500 | 6.5 | 40.9 | 40.9 | 1109 | 762 | 234,392,931 | 410 | events,mocap,realsense_color,realsense_depth |
| trajectory_036 | train | antena | 5500 | 6.5 | 41.4 | 41.4 | 1142 | 1044 | 178,891,723 | 363 | events,mocap,realsense_color,realsense_depth |
| trajectory_037 | train | antena | 3450 | 31.4 | 41.4 | 41.4 | 1152 | 776 | 261,336,705 | 275 | events,mocap,realsense_color,realsense_depth |
| trajectory_038 | train | antena | 4900 | 17.8 | 40.9 | 40.9 | 1139 | 1075 | 136,197,777 | 339 | events,mocap,realsense_color,realsense_depth |
| trajectory_039 | train | antena | 3350 | 51.7 | 40.9 | 40.9 | 1107 | 866 | 206,328,881 | 409 | events,mocap,realsense_color,realsense_depth |
| trajectory_040 | train | antena_1_solar | 5300 | 37.4 | 40.9 | 40.9 | 1219 | 399 | 261,022,762 | 409 | events,mocap,realsense_color,realsense_depth |
| trajectory_041 | train | antena_1_solar | 5300 | 37.4 | 40.9 | 40.9 | 1221 | 923 | 233,031,650 | 409 | events,mocap,realsense_color,realsense_depth |
| trajectory_042 | train | antena_1_solar | 5300 | 37.4 | 40.9 | 40.9 | 1219 | 324 | 374,864,071 | 391 | events,mocap,realsense_color,realsense_depth |
| trajectory_043 | train | antena_1_solar | 5300 | 5.7 | 40.9 | 40.9 | 1226 | 400 | 291,203,792 | 409 | events,mocap,realsense_color,realsense_depth |
| trajectory_044 | train | antena_1_solar | 5300 | 5.7 | 40.9 | 40.9 | 1222 | 253 | 186,562,057 | 408 | events,mocap,realsense_color,realsense_depth |
| trajectory_045 | train | antena_1_solar | 5300 | 5.7 | 128.5 | nan | 3461 | 2079 | 183,505,870 | 993 | events,realsense_color,realsense_depth |
| trajectory_046 | test | antena_1_solar | 5400 | 84.3 | 40.9 | 40.9 | 1225 | 267 | 175,629,321 | 410 | events,mocap,realsense_color,realsense_depth |
| trajectory_047 | test | antena_1_solar | 5400 | 84.3 | 41.5 | 41.5 | 1239 | 610 | 309,968,787 | 412 | events,mocap,realsense_color,realsense_depth |
| trajectory_048 | train | antena_1_solar | 6050 | 22.9 | 41.5 | 41.5 | 1231 | 600 | 106,494,696 | 414 | events,mocap,realsense_color,realsense_depth |
| trajectory_049 | train | antena_1_solar | 4750 | 90.7 | 41.4 | 41.4 | 1240 | 1121 | 261,981,854 | 414 | events,mocap,realsense_color,realsense_depth |
| trajectory_050 | train | antena_1_solar | 2950 | 95.5 | 40.9 | 40.9 | 1218 | 772 | 379,178,987 | 409 | events,lidar,mocap,realsense_color,realsense_depth |
| trajectory_051 | train | antena_1_solar | 4650 | 48.8 | 40.9 | 40.9 | 1225 | 795 | 340,086,687 | 409 | events,mocap,realsense_color,realsense_depth |
| trajectory_052 | test | antena_1_solar | 4450 | 18.4 | 40.9 | 40.9 | 1203 | 1165 | 72,860,362 | 409 | events,mocap,realsense_color,realsense_depth |
| trajectory_053 | test | antena_1_solar | 4450 | 18.4 | 40.9 | 40.9 | 1227 | 853 | 252,452,056 | 409 | events,mocap,realsense_color,realsense_depth |
| trajectory_054 | train | antena_1_solar | 4450 | 3.9 | 40.9 | 40.9 | 1219 | 1208 | 7,311,363 | 409 | events,mocap,realsense_color,realsense_depth |
| trajectory_055 | train | antena_1_solar | 4450 | 3.9 | 40.9 | 40.8 | 1216 | 1063 | 90,222,326 | 409 | events,mocap,realsense_color,realsense_depth |
| trajectory_056 | train | antena_1_solar | 4450 | 3.9 | 40.9 | 40.9 | 1219 | 1100 | 155,759,413 | 408 | events,mocap,realsense_color,realsense_depth |
| trajectory_057 | test | antena_1_solar | 3700 | 23.9 | 40.9 | 40.9 | 1223 | 935 | 507,706,948 | 409 | events,mocap,realsense_color,realsense_depth |
| trajectory_058 | test | antena_1_solar | 3700 | 23.9 | 40.9 | 40.9 | 1211 | 1168 | 168,805,903 | 409 | events,mocap,realsense_color,realsense_depth |
| trajectory_059 | test | antena_1_solar | 3700 | 23.9 | 41.4 | 41.4 | 1233 | 1184 | 87,772,836 | 412 | events,mocap,realsense_color,realsense_depth |
| trajectory_060 | test | antena_1_solar | 3700 | 23.9 | 41.4 | 41.4 | 1231 | 1225 | 25,004,482 | 414 | events,mocap,realsense_color,realsense_depth |
| trajectory_061 | test | antena_1_solar | 3700 | 23.9 | 40.9 | 40.9 | 1227 | 919 | 346,996,009 | 402 | events,mocap,realsense_color,realsense_depth |
| trajectory_062 | test | antena_1_solar | 5050 | 67.3 | 40.9 | 40.9 | 1226 | 596 | 340,316,127 | 405 | events,mocap,realsense_color,realsense_depth |
| trajectory_063 | train | antena_1_solar | 5050 | 15.4 | 40.9 | 40.9 | 1225 | 762 | 248,363,569 | 409 | events,mocap,realsense_color,realsense_depth |
| trajectory_064 | train | antena_1_solar | 5050 | 15.4 | 40.9 | 40.9 | 1225 | 717 | 246,334,847 | 408 | events,mocap,realsense_color,realsense_depth |
| trajectory_065 | train | antena_1_solar | 5050 | 15.4 | 40.9 | 40.9 | 1223 | 1022 | 98,005,427 | 410 | events,mocap,realsense_color,realsense_depth |
| trajectory_066 | train | antena_1_solar | 5050 | 15.4 | 41.4 | 41.4 | 1238 | 1055 | 101,384,150 | 415 | events,mocap,realsense_color,realsense_depth |
| trajectory_067 | train | antena_1_solar | 6500 | 14.4 | 41.4 | 41.4 | 1238 | 1148 | 49,695,766 | 414 | events,mocap,realsense_color,realsense_depth |
| trajectory_068 | train | antena_1_solar | 6500 | 14.4 | 41.4 | 41.4 | 1233 | 1186 | 23,114,183 | 415 | events,mocap,realsense_color,realsense_depth |
| trajectory_069 | train | antena_1_solar | 6500 | 14.4 | 41.3 | 41.3 | 1231 | 805 | 235,055,784 | 413 | events,mocap,realsense_color,realsense_depth |
| trajectory_070 | train | antena_1_solar | 6500 | 14.4 | 41.4 | 41.4 | 1225 | 878 | 199,451,068 | 414 | events,mocap,realsense_color,realsense_depth |
| trajectory_071 | train | antena_1_solar | 6500 | 14.4 | 41.4 | 41.4 | 1239 | 1029 | 187,406,722 | 414 | events,mocap,realsense_color,realsense_depth |
| trajectory_072 | train | antena_1_solar | 3000 | 11.7 | 41.4 | 41.4 | 1230 | 1070 | 135,262,044 | 413 | events,mocap,realsense_color,realsense_depth |
| trajectory_073 | train | antena_1_solar | 3000 | 11.7 | 41.4 | 41.4 | 1242 | 570 | 410,994,050 | 414 | events,mocap,realsense_color,realsense_depth |
| trajectory_074 | train | antena_1_solar | 3000 | 11.7 | 41.4 | 41.4 | 1242 | 675 | 382,311,314 | 414 | events,mocap,realsense_color,realsense_depth |
| trajectory_075 | train | antena_1_solar | 3000 | 11.7 | 40.9 | 40.9 | 1222 | 995 | 127,536,864 | 409 | events,mocap,realsense_color,realsense_depth |
| trajectory_076 | train | antena_1_solar | 3000 | 11.7 | 40.9 | 40.9 | 1224 | 1135 | 69,851,190 | 409 | events,mocap,realsense_color,realsense_depth |
| trajectory_077 | train | antena_1_solar | 3000 | 11.7 | 40.9 | 40.9 | 1220 | 1094 | 87,686,475 | 410 | events,mocap,realsense_color,realsense_depth |
| trajectory_078 | train | antena_1_solar | 3350 | 32.2 | 40.9 | 40.9 | 1225 | 1194 | 94,266,499 | 409 | events,mocap,realsense_color,realsense_depth |
| trajectory_079 | train | antena_1_solar | 3350 | 32.2 | 40.9 | 40.9 | 1226 | 1175 | 61,510,985 | 409 | events,mocap,realsense_color,realsense_depth |
| trajectory_080 | train | antena_1_solar | 3350 | 32.2 | 40.9 | 40.9 | 1218 | 1153 | 107,526,770 | 408 | events,mocap,realsense_color,realsense_depth |
| trajectory_081 | train | antena_1_solar | 3350 | 32.2 | 40.9 | 40.9 | 1224 | 847 | 183,933,025 | 410 | events,mocap,realsense_color,realsense_depth |
| trajectory_082 | train | antena_1_solar | 3350 | 32.2 | 40.9 | 40.9 | 1217 | 753 | 253,124,883 | 409 | events,mocap,realsense_color,realsense_depth |
| trajectory_083 | train | antena_1_solar | 4000 | 13 | 40.9 | 40.9 | 1227 | 866 | 168,547,541 | 409 | events,mocap,realsense_color,realsense_depth |
| trajectory_084 | train | antena_1_solar | 4000 | 13 | 40.9 | 40.9 | 1226 | 869 | 427,845,528 | 409 | events,mocap,realsense_color,realsense_depth |
| trajectory_085 | train | antena_1_solar | 4000 | 13 | 40.9 | 40.9 | 1221 | 1005 | 322,302,976 | 409 | events,mocap,realsense_color,realsense_depth |
| trajectory_086 | train | antena_1_solar | 4000 | 13 | 41.4 | 41.4 | 1239 | 1014 | 228,300,249 | 414 | events,mocap,realsense_color,realsense_depth |
| trajectory_087 | train | antena_1_solar | 6100 | 90 | 41.4 | 41.4 | 1195 | 539 | 476,085,479 | 392 | events,lidar,mocap,realsense_color,realsense_depth |
| trajectory_088 | train | antena_1_solar | 6100 | 90 | 40.9 | 40.9 | 1067 | 963 | 188,283,239 | 354 | events,mocap,realsense_color,realsense_depth |
| trajectory_089 | train | antena_1_solar | 6100 | 90 | 41.0 | 40.9 | 1219 | 990 | 294,179,666 | 409 | events,mocap,realsense_color,realsense_depth |
| trajectory_090 | train | antena_1_solar | 6100 | 90 | 40.9 | 40.9 | 1206 | 696 | 537,186,729 | 380 | events,mocap,realsense_color,realsense_depth |
| trajectory_091 | train | antena_1_solar | 6100 | 90 | 40.9 | 40.9 | 1222 | 981 | 299,505,099 | 405 | events,mocap,realsense_color,realsense_depth |
| trajectory_092 | train | antena_1_solar | 3700 | 30 | 40.9 | 40.8 | 1223 | 741 | 270,899,012 | 409 | events,mocap,realsense_color,realsense_depth |
| trajectory_093 | train | antena_1_solar | 3700 | 30 | 45.1 | 45.1 | 1339 | 812 | 344,880,947 | 447 | events,mocap,realsense_color,realsense_depth |
| trajectory_094 | train | antena_1_solar | 3700 | 30 | 40.9 | 40.9 | 1211 | 1035 | 229,508,497 | 402 | events,mocap,realsense_color,realsense_depth |
| trajectory_095 | train | antena_1_solar | 3700 | 30 | 40.9 | 40.9 | 1219 | 778 | 437,862,014 | 394 | events,mocap,realsense_color,realsense_depth |
| trajectory_096 | train | antena_1_solar | 3700 | 30 | 40.9 | 40.9 | 1210 | 1034 | 282,464,239 | 410 | events,mocap,realsense_color,realsense_depth |
| trajectory_097 | train | antena_1_solar | 3700 | 30 | 41.0 | 40.9 | 1227 | 700 | 434,166,888 | 410 | events,mocap,realsense_color,realsense_depth |
| trajectory_098 | train | antena_1_solar | 3700 | 30 | 41.6 | 41.6 | 1243 | 743 | 398,368,185 | 416 | events,mocap,realsense_color,realsense_depth |

</details>

## Hugging Face footprint (OSHDataset/oshd, recursive tree listing)

- v3 total 859.1 GB, 83649 files
- v4 total 1094.4 GB, 87319 files

| folder | v3 [GB] | v4 [GB] |
|---|---:|---:|
| calibration | 0.01 | 0.01 |
| coregistered | 0.00 | 71.46 |
| events | 75.73 | 75.73 |
| firefly | 90.97 | 90.97 |
| imu | 0.01 | 0.01 |
| isolated | 0.00 | 91.53 |
| isolated_coregistered | 0.00 | 63.95 |
| lidar | 4.37 | 4.37 |
| metadata | 0.03 | 0.03 |
| mocap | 0.14 | 0.14 |
| models | 2.42 | 2.42 |
| realsense_color | 11.95 | 11.95 |
| realsense_depth | 21.21 | 21.21 |
| robot_messages | 0.05 | 0.05 |
| sim_3d_depth | 23.49 | 23.49 |
| sim_3d_events | 156.24 | 156.24 |
| sim_3d_imu | 0.83 | 0.83 |
| sim_3d_lidar | 14.34 | 14.34 |
| sim_3d_mocap | 3.12 | 3.12 |
| sim_3d_rgb | 111.96 | 111.96 |
| sim_3d_semantic | 3.10 | 3.10 |
| sim_3d_steps | 0.54 | 0.54 |
| sim_zerog_depth | 33.62 | 33.62 |
| sim_zerog_events | 132.06 | 132.06 |
| sim_zerog_imu | 0.52 | 0.52 |
| sim_zerog_joint_states | 0.50 | 0.50 |
| sim_zerog_lidar | 66.17 | 66.17 |
| sim_zerog_mocap | 2.06 | 2.06 |
| sim_zerog_rgb | 101.45 | 101.45 |
| sim_zerog_semantic | 1.92 | 1.92 |
| sim_zerog_steps | 0.31 | 0.31 |
| twin_replay | 0.00 | 8.34 |
