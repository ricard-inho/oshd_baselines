# FoundationPose (tracking), sim_3d / orbit / test (TRACK_ORACLE_INIT)

313200 samples (1-frame stride) from 522 trajectories; benchmark v3.

Paper row (means, rotation up to the measured symmetries): e_t = 127.88 cm, e_q = 14.2°, S = 0.354

Measured symmetries (for the `sym` columns): satellite_mockup: Rx180, Ry180, Rz180; venus_express: none; cubesat232586219: Rz180; cubesat1748007836: Rz180; gateway: none; iss: none; cubesat1263471559: Rz180; cubesat231736037: Rz180; cubesat1678875166: Rz180; cubesat1236406086: Rz180; cubesat445170843: Rz180; cubesat861888097: Rz180; cubesat193826911: Rz180; cubesat196563188: Rz180; cubesat473700257: Rz180; cubesat1505641080: Rz180; cubesat837953225: Rz180; cubesat195360604: Rz180; cubesat707717709: Rz180; cubesat1735248851: Rz180; cubesat1646950506: Rz180; cubesat378603591: Rz180; cubesat471017744: Rz180; nasa_asteroid_1996_hw1: none; esa_iso: none; esa_philae: none; esa_67p: none; nasa_acrimsat_a: Rz180; esa_venus_express: none; esa_bepi_mtm: Rz180; esa_cassini: none; esa_cheops: none; esa_bepi_mcs: none; esa_proba_3: none; nasa_asteroid_bennu: none; nasa_asteroid_golevka: none; nasa_asteroid_itokawa: none; nasa_clementine: none; nasa_cloudsat_a: none; nasa_cubesat_1_ru_generic: none; nasa_cubesat_mirata: none; nasa_cygnss: Ry180; nasa_eo_1: none; nasa_firefly: Ry180; nasa_ibex: none; nasa_icesat_b: none; nasa_icon: none; nasa_juno_a: none; nasa_landsat_8: none; nasa_llcd: Rz180; nasa_maven_b: none; nasa_sac_c: Rz180; nasa_tdrs_a: Rz180; nasa_tdrs_b: Rz180; nasa_themis: Rx180, Ry180, Rz180; cubesat84661008: Rz180; cubesat1590713670: Rz180; cubesat1958464102: Rz180; cubesat709978367: Rz180; cubesat1000733288: Rz180; cubesat589732451: Rz180; cubesat182952622: Rz180; cubesat2007677135: Rz180; cubesat1457271242: Rz180; cubesat1901947607: Rz180; cubesat744059442: Rz180; cubesat366565137: Rz180; cubesat259331428: Rz180; cubesat213491634: Rz180; cubesat925639238: Rz180; cubesat813562034: Rz180; cubesat1933768940: Rz180; cubesat1585488380: Rz180; cubesat1352229998: Rz180; cubesat1612543346: Rz180; cubesat230502175: Rz180; cubesat1005840674: Rz180.

| group | samples | coverage | e_t med (cm) | e_t mean (cm) | e_q med (°) | e_q sym med (°) | e_q sym mean (°) | 5cm/5° | 5cm/5° sym | ADD<0.1d | ADD sym<0.1d | ADD-S<0.1d | AUC ADD-S | SPEED | SPEED sym | Hz |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| all | 313200 | 0.661 | 5.13 | 127.88 | 3.03 | 2.21 | 14.17 | 0.211 | 0.293 | 0.472 | 0.583 | 0.622 | 0.544 | 0.897 | 0.354 | 31.82 |
| kind=cubesat | 73800 | 0.582 | 1.76 | 35.98 | 9.31 | 2.61 | 24.39 | 0.243 | 0.358 | 0.306 | 0.457 | 0.541 | 0.467 | 1.428 | 0.565 | 33.12 |
| kind=gateway | 37800 | 0.562 | 54.36 | 212.40 | 2.09 | 2.09 | 8.60 | 0.001 | 0.001 | 0.526 | 0.526 | 0.539 | 0.470 | 0.208 | 0.208 | 34.01 |
| kind=iss | 37800 | 0.030 | 3942.87 | 4968.79 | 44.08 | 44.08 | 51.74 | 0.000 | 0.000 | 0.007 | 0.007 | 0.010 | 0.006 | 1.404 | 1.404 | 28.77 |
| kind=satellite_mockup | 55800 | 0.807 | 2.57 | 56.58 | 176.31 | 1.89 | 6.15 | 0.270 | 0.577 | 0.351 | 0.767 | 0.773 | 0.679 | 1.878 | 0.256 | 30.20 |
| kind=usd | 68400 | 0.844 | 8.60 | 192.25 | 2.11 | 2.09 | 15.09 | 0.305 | 0.305 | 0.728 | 0.734 | 0.778 | 0.682 | 0.414 | 0.373 | 32.98 |
| kind=venus_express | 39600 | 0.981 | 6.79 | 29.81 | 2.48 | 2.48 | 12.76 | 0.305 | 0.305 | 0.901 | 0.901 | 0.958 | 0.847 | 0.255 | 0.255 | 30.55 |
| range_bin=[1.0, 2.0) | 18719 | 0.856 | 1.54 | 18.07 | 6.72 | 2.56 | 26.40 | 0.382 | 0.572 | 0.446 | 0.699 | 0.812 | 0.691 | 1.505 | 0.566 | 34.45 |
| range_bin=[2.0, inf) | 294481 | 0.648 | 5.67 | 137.10 | 2.93 | 2.19 | 13.14 | 0.200 | 0.275 | 0.473 | 0.576 | 0.610 | 0.535 | 0.846 | 0.336 | 31.71 |
