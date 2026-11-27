#!/usr/bin/env bash
# Table II event rows: SPNv2 on time surfaces, real <-> twin (baselines/spnv2 `spnv2-list`, experiments
# real_events / twin_events). Train both directions, predict cross-domain and in-domain, score.
set -euo pipefail
cd "$(dirname "$0")/../../.."
P="uv run --project baselines/spnv2 spnv2-list"
E="uv run --project bench oshd-bench sim-eval"
L="flock work/gpu.lock"
R=baselines/spnv2/results
for exp in real_events twin_events; do
  $P convert --exp $exp --workers 12
  $L $P train --exp $exp
done
$L $P predict --exp real_events --run-dir results/sim/twin_test_v3
$L $P predict --exp real_events --run-dir results/real/real_events_test_v3
$L $P predict --exp twin_events --run-dir results/real/real_events_test_v3
$L $P predict --exp twin_events --run-dir results/sim/twin_test_v3
$E --run-dir results/sim/twin_test_v3 --pred $R/twin_test_v3/predictions_REAL_EVENTS.parquet
$E --run-dir results/real/real_events_test_v3 --pred $R/real_events_test_v3/predictions_REAL_EVENTS.parquet
$E --run-dir results/real/real_events_test_v3 --pred $R/real_events_test_v3/predictions_TWIN_EVENTS.parquet
$E --run-dir results/sim/twin_test_v3 --pred $R/twin_test_v3/predictions_TWIN_EVENTS.parquet
echo ALL DONE
