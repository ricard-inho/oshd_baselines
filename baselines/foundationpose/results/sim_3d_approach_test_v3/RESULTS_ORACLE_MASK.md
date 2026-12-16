# FoundationPose, sim_3d / approach / test (ORACLE_MASK)

10751 samples (10-frame stride) from 186 trajectories; benchmark v3.

Paper row (means, rotation up to the measured symmetries): e_t = 298.18 cm, e_q = 21.7°, S = 0.431

Measured symmetries (for the `sym` columns): iss: none; gateway: none; cubesat211928263: Rz180; venus_express: none; cubesat1197890062: Rz180; satellite_mockup: Rx180, Ry180, Rz180; cubesat1388427278: Rz180; cubesat1339011763: Rz180; cubesat182675366: Rz180; cubesat1905232101: Rz180; cubesat1957604054: Rz180; cubesat225234081: Rz180; esa_bepi_mtm: Rz180; nasa_asteroid_toutatis: none; nasa_firefly: Ry180; nasa_near_shoemaker: Rz180; cubesat1899266792: Rz180; cubesat147413585: Rz180; cubesat648569755: Rz180; cubesat869209478: Rz180; cubesat1272867114: Rz180; cubesat2083625080: Rz180; cubesat1366036616: Rz180; cubesat1945867838: Rz180; cubesat1879562783: Rz180; cubesat1451052134: Rz180.

| group | samples | coverage | e_t med (cm) | e_t mean (cm) | e_q med (°) | e_q sym med (°) | e_q sym mean (°) | 5cm/5° | 5cm/5° sym | ADD<0.1d | ADD sym<0.1d | ADD-S<0.1d | AUC ADD-S | SPEED | SPEED sym | Hz |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| all | 10751 | 0.843 | 5.67 | 298.18 | 3.26 | 2.44 | 21.67 | 0.256 | 0.349 | 0.581 | 0.701 | 0.779 | 0.666 | 0.906 | 0.431 | 0.51 |
| kind=cubesat | 3101 | 0.839 | 1.20 | 6.16 | 2.87 | 2.28 | 22.51 | 0.502 | 0.581 | 0.582 | 0.674 | 0.811 | 0.690 | 0.799 | 0.421 | 0.67 |
| kind=gateway | 1754 | 0.925 | 44.40 | 155.92 | 2.03 | 2.03 | 15.63 | 0.003 | 0.003 | 0.829 | 0.829 | 0.879 | 0.768 | 0.316 | 0.316 | 0.46 |
| kind=iss | 1735 | 0.595 | 839.07 | 2300.93 | 14.90 | 14.90 | 62.93 | 0.000 | 0.000 | 0.307 | 0.307 | 0.374 | 0.271 | 1.355 | 1.355 | 0.37 |
| kind=satellite_mockup | 2138 | 0.888 | 2.57 | 7.95 | 177.13 | 1.92 | 7.11 | 0.287 | 0.632 | 0.362 | 0.823 | 0.843 | 0.738 | 1.824 | 0.146 | 0.52 |
| kind=usd | 605 | 0.812 | 6.01 | 43.80 | 2.12 | 1.88 | 17.24 | 0.294 | 0.332 | 0.709 | 0.736 | 0.785 | 0.699 | 0.582 | 0.322 | 0.63 |
| kind=venus_express | 1418 | 0.998 | 7.16 | 15.54 | 2.68 | 2.68 | 18.05 | 0.279 | 0.279 | 0.884 | 0.884 | 0.981 | 0.845 | 0.331 | 0.331 | 0.43 |
| range_bin=[1.0, 2.0) | 861 | 0.878 | 0.97 | 6.24 | 2.78 | 2.08 | 17.42 | 0.521 | 0.653 | 0.583 | 0.742 | 0.841 | 0.728 | 0.936 | 0.339 | 0.66 |
| range_bin=[2.0, inf) | 9890 | 0.840 | 6.91 | 324.75 | 3.32 | 2.47 | 22.06 | 0.233 | 0.323 | 0.581 | 0.697 | 0.773 | 0.660 | 0.903 | 0.440 | 0.50 |
