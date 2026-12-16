#!/usr/bin/env bash
# Table II on the lab twin re-rendered with the calibrated mockup appearance
# (osh_dataset_pipeline sim/twin_light, campaign sim/scenarios/campaign_twin_cal.yaml).
# 1. local dataset root: the downloaded dataset with the re-rendered twin in place of benchmark_v3's
# 2. sample lists of the re-rendered twin (same benchmark_v3 trajectories / settings as twin_*_v3)
# 3. SPNv2 RGB + events: train on the new twin, predict, score; the real RGB model is retrained here
#    (the paper's REAL checkpoint is not on this machine), scored on the real test as REAL_RETRAIN
# 4. FoundationPose on the new twin test split
# Env: PIPE (osh_dataset_pipeline checkout), OVERLAY (dataset root to build), STEPS (default "1 2 3 4")
set -euo pipefail
cd "$(dirname "$0")/.."
PIPE=${PIPE:-$HOME/osh_dataset/osh_dataset_pipeline}
NEW=$PIPE/sim_data/hf/srb_sim_twincal
export OSH_DATASET_ROOT=${OVERLAY:-$HOME/oshd_twincal/OSHDataset--oshd}
STEPS=${STEPS:-"1 2 3 4"}
B="uv run --project bench oshd-bench"
P="uv run --project baselines/spnv2 spnv2-list"
L="flock work/gpu.lock"
R=baselines/spnv2/results
step() { [[ " $STEPS " == *" $1 "* ]]; }

if step 1; then
  python3 "$PIPE/sim/twin_light/build_overlay.py" "$NEW" "$PIPE/sim_data/hf/srb_sim_inspection" \
      "$HOME/.cache/oshd/OSHDataset--oshd" "$OSH_DATASET_ROOT"
fi
if step 2; then
  $B sim-prepare --benchmark v3 --domain twin --task all --split train --sensor rgb --stride 5 --out results/sim/twincal_train_v3
  $B sim-prepare --benchmark v3 --domain twin --task all --split test --sensor rgb --stride 10 --out results/sim/twincal_test_v3
fi
if step 3; then
  for exp in twin_cal twin_cal_events real; do
    $P convert --exp $exp --workers 12
    [ -f work/spnv2/OSHDataset--oshd/runs/$exp/antena_1_solar/model.pth.tar ] || $L $P train --exp $exp
  done
  $L $P predict --exp twin_cal --run-dir results/real/real_realsense_color_test_v3
  $L $P predict --exp twin_cal --run-dir results/sim/twincal_test_v3
  $L $P predict --exp twin_cal_events --run-dir results/real/real_events_test_v3
  $L $P predict --exp twin_cal_events --run-dir results/sim/twincal_test_v3
  $L $P predict --exp real --run-dir results/sim/twincal_test_v3
  $L $P predict --exp real --run-dir results/real/real_realsense_color_test_v3 --setting REAL_RETRAIN  # Aman's REAL kept
  $L $P predict --exp real_events --run-dir results/sim/twincal_test_v3
  $B sim-eval --run-dir results/real/real_realsense_color_test_v3 --pred $R/real_realsense_color_test_v3/predictions_TWIN_CAL.parquet
  $B sim-eval --run-dir results/sim/twincal_test_v3 --pred $R/twincal_test_v3/predictions_TWIN_CAL.parquet
  $B sim-eval --run-dir results/real/real_events_test_v3 --pred $R/real_events_test_v3/predictions_TWIN_CAL_EVENTS.parquet
  $B sim-eval --run-dir results/sim/twincal_test_v3 --pred $R/twincal_test_v3/predictions_TWIN_CAL_EVENTS.parquet
  $B sim-eval --run-dir results/sim/twincal_test_v3 --pred $R/twincal_test_v3/predictions_REAL.parquet
  $B sim-eval --run-dir results/real/real_realsense_color_test_v3 --pred $R/real_realsense_color_test_v3/predictions_REAL_RETRAIN.parquet
  $B sim-eval --run-dir results/sim/twincal_test_v3 --pred $R/twincal_test_v3/predictions_REAL_EVENTS.parquet
fi
if step 4; then
  export FP_IMAGE=${FP_IMAGE:-oshd-foundationpose:a1b694b-sm86}
  export FP_DOCKER_ARGS="-v $(realpath "$NEW"):$(realpath "$NEW")"
  mkdir -p baselines/foundationpose/results/twincal_test_v3
  baselines/foundationpose/docker/run.sh python -m fp_oshd.predict_sim --run-dir "$PWD/results/sim/twincal_test_v3" \
      --setting ORACLE_MASK --debug-every 100 --resume \
      > baselines/foundationpose/results/twincal_test_v3/predict_ORACLE_MASK.log 2>&1
  $B sim-eval --run-dir results/sim/twincal_test_v3 \
      --pred baselines/foundationpose/results/twincal_test_v3/predictions_ORACLE_MASK.parquet
fi
echo ALL DONE
