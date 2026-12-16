# Detector SIM_TWIN_REAL on twin_test_v3

mask IoU mean counts a missed positive as 0; AP = top-1 detection per frame, VOC all-point; positives = frames whose GT mask has >= 20 px.

| group | samples | positives | detected | recall_box50 | AP_box50 | AP_mask50 | AP_mask75 | AP_mask50_95 | mask_iou_mean | mask_iou_median_det |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| all | 3038 | 3038 | 1.000 | 1.000 | 1.000 | 1.000 | 0.999 | 0.941 | 0.952 | 0.956 |
| object=real_antena | 1511 | 1511 | 1.000 | 1.000 | 1.000 | 0.999 | 0.999 | 0.939 | 0.951 | 0.955 |
| object=real_antena_1_solar | 1527 | 1527 | 1.000 | 1.000 | 1.000 | 1.000 | 0.999 | 0.944 | 0.953 | 0.956 |
| range_bin=[0.0, 0.5) | 880 | 880 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.948 | 0.960 | 0.963 |
| range_bin=[0.5, 1.0) | 1047 | 1047 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.968 | 0.955 | 0.957 |
| range_bin=[1.0, 2.0) | 1053 | 1053 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.926 | 0.944 | 0.949 |
| range_bin=[2.0, 5.0) | 58 | 58 | 1.000 | 1.000 | 1.000 | 0.982 | 0.966 | 0.872 | 0.911 | 0.929 |
