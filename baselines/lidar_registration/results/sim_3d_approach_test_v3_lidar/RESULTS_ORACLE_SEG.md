# LiDAR-to-CAD ICP, sim_3d / approach / test (ORACLE_SEG)

10790 samples (5-frame stride) from 186 trajectories; benchmark v3.

Paper row (means, rotation up to the measured symmetries): e_t = 217.00 cm, e_q = 15.5°, S = 0.307

Measured symmetries (for the `sym` columns): iss: none; gateway: none; cubesat211928263: Rz180; venus_express: none; cubesat1197890062: Rz180; satellite_mockup: Rx180, Ry180, Rz180; cubesat1388427278: Rz180; cubesat1339011763: Rz180; cubesat182675366: Rz180; cubesat1905232101: Rz180; cubesat1957604054: Rz180; cubesat225234081: Rz180; esa_bepi_mtm: Rz180; nasa_asteroid_toutatis: none; nasa_firefly: Ry180; nasa_near_shoemaker: Rz180; cubesat1899266792: Rz180; cubesat147413585: Rz180; cubesat648569755: Rz180; cubesat869209478: Rz180; cubesat1272867114: Rz180; cubesat2083625080: Rz180; cubesat1366036616: Rz180; cubesat1945867838: Rz180; cubesat1879562783: Rz180; cubesat1451052134: Rz180.

| group | samples | coverage | e_t med (cm) | e_t mean (cm) | e_q med (°) | e_q sym med (°) | e_q sym mean (°) | 5cm/5° | 5cm/5° sym | ADD<0.1d | ADD sym<0.1d | ADD-S<0.1d | AUC ADD-S | SPEED | SPEED sym | Hz |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| all | 10790 | 1.000 | 0.67 | 217.00 | 0.29 | 0.15 | 15.50 | 0.550 | 0.793 | 0.591 | 0.833 | 0.990 | 0.905 | 1.145 | 0.307 | 0.33 |
| kind=cubesat | 3105 | 1.000 | 0.10 | 0.99 | 89.96 | 0.17 | 7.84 | 0.460 | 0.897 | 0.468 | 0.910 | 0.997 | 0.953 | 1.542 | 0.140 | 0.38 |
| kind=gateway | 1763 | 1.000 | 1.43 | 49.07 | 0.07 | 0.07 | 5.41 | 0.934 | 0.934 | 0.961 | 0.961 | 0.991 | 0.964 | 0.106 | 0.106 | 0.30 |
| kind=iss | 1739 | 1.000 | 1357.84 | 1256.87 | 0.61 | 0.61 | 57.80 | 0.314 | 0.314 | 0.469 | 0.469 | 0.976 | 0.771 | 1.153 | 1.153 | 0.23 |
| kind=satellite_mockup | 2133 | 1.000 | 0.43 | 14.39 | 179.82 | 0.16 | 2.42 | 0.263 | 0.839 | 0.263 | 0.842 | 0.980 | 0.857 | 2.206 | 0.081 | 0.37 |
| kind=usd | 624 | 1.000 | 0.73 | 26.64 | 0.22 | 0.21 | 9.89 | 0.787 | 0.857 | 0.931 | 0.942 | 0.997 | 0.955 | 0.433 | 0.182 | 0.37 |
| kind=venus_express | 1426 | 1.000 | 0.71 | 13.21 | 0.21 | 0.21 | 15.11 | 0.884 | 0.884 | 0.891 | 0.891 | 0.998 | 0.940 | 0.277 | 0.277 | 0.33 |
| range_bin=[1.0, 2.0) | 872 | 1.000 | 0.08 | 0.73 | 90.11 | 0.15 | 6.74 | 0.445 | 0.915 | 0.445 | 0.915 | 0.999 | 0.948 | 1.612 | 0.121 | 0.37 |
| range_bin=[2.0, inf) | 9918 | 1.000 | 0.79 | 236.01 | 0.27 | 0.15 | 16.28 | 0.559 | 0.783 | 0.604 | 0.826 | 0.989 | 0.901 | 1.104 | 0.323 | 0.33 |
