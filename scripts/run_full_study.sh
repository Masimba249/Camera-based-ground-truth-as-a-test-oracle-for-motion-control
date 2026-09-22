#!/usr/bin/env bash
# Reproduce every number in the documentation, from a clean checkout.
#
#   ./scripts/run_full_study.sh [runs_per_condition]
#
# Takes roughly 30-60 minutes on a laptop. Everything lands under results/study/.
set -euo pipefail

RUNS="${1:-10}"
OUT="results/study"
PY="${PYTHON:-python}"

mkdir -p "$OUT"
echo "=============================================================="
echo " Camera-based ground truth as a test oracle for motion control"
echo " Full study, $RUNS runs per condition"
echo "=============================================================="

echo
echo "### 1/4  Oracle validation  (docs/accuracy.md)"
$PY -m motion_oracle experiment oracle-accuracy \
    --grid-x 7 --grid-y 5 --repeats 3 --runs 3 --output "$OUT/oracle-accuracy" \
    | tee "$OUT/oracle-accuracy.txt"

echo
echo "### 2/4  Regression sensitivity  (docs/traceability.md)"
for fault in wheel_radius wheel_imbalance track_width pid_gain command_latency; do
  echo "--- $fault"
  $PY -m motion_oracle experiment sensitivity \
      --fault-type "$fault" --runs "$RUNS" --output "$OUT/sensitivity-$fault" \
      | tee "$OUT/sensitivity-$fault.txt"
done

echo
echo "### 3/4  Sequential versus fixed-sample  (docs/statistics.md)"
$PY -m motion_oracle experiment sprt-vs-fixed \
    --metric odometry_distance_error_abs_pct --runs "$RUNS" --trials 3000 \
    --output "$OUT/sprt-vs-fixed" | tee "$OUT/sprt-vs-fixed.txt"

echo
echo "### 4/4  Acceptance gate: golden plus every injected regression"
echo "         (this is the traceability matrix)"
for cfg in default regression_wheel_radius regression_wheel_imbalance \
           regression_track_width regression_pid_gain regression_command_latency; do
  echo "--- $cfg"
  # A rejected build exits 1, which is the expected outcome for five of these
  # six, so the exit code is reported rather than allowed to abort the script.
  set +e
  $PY -m motion_oracle gate -c "$cfg.yaml" --maneuvers default \
      --runs "$RUNS" --sequential --results-dir "$OUT/gates" --session "$cfg"
  echo "    exit code $?   (0 accepted, 1 rejected, 2 error, 3 inconclusive)"
  set -e
done

echo
echo "Done. Reports under $OUT/"
echo "Expected: default ACCEPTED, all five regressions REJECTED."
