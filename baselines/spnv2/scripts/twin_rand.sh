#!/usr/bin/env bash
# Twin -> real with appearance randomisation (src/spnv2_oshd/randomize.py): RGB and events.
# Train on the twin train split, predict on the real test lists and (in-domain reference) the twin test list, score.
set -euo pipefail
cd "$(dirname "$0")/../../.."
P="uv run --project baselines/spnv2 spnv2-list"
E="uv run --project bench oshd-bench sim-eval"
L="flock work/gpu.lock"
R=baselines/spnv2/results
for exp in twin_rand twin_events_rand; do
  $P convert --exp $exp --workers 12
  $L $P train --exp $exp
done
$L $P predict --exp twin_rand --run-dir results/real/real_realsense_color_test_v3
$L $P predict --exp twin_rand --run-dir results/sim/twin_test_v3
$L $P predict --exp twin_events_rand --run-dir results/real/real_events_test_v3
$L $P predict --exp twin_events_rand --run-dir results/sim/twin_test_v3
$E --run-dir results/real/real_realsense_color_test_v3 --pred $R/real_realsense_color_test_v3/predictions_TWIN_RAND.parquet
$E --run-dir results/sim/twin_test_v3 --pred $R/twin_test_v3/predictions_TWIN_RAND.parquet
$E --run-dir results/real/real_events_test_v3 --pred $R/real_events_test_v3/predictions_TWIN_EVENTS_RAND.parquet
$E --run-dir results/sim/twin_test_v3 --pred $R/twin_test_v3/predictions_TWIN_EVENTS_RAND.parquet
echo ALL DONE
