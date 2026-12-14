#!/bin/bash
# Runs the test bed on one machine, P runs at a time (default 2), Gurobi with one thread per run.
# Usage (repository root): bash jobs/run_testbed_local.sh <main|round0|ordered> <outdir> [P]
# (INSTANCES=<file> selects other instances than jobs/testbed_instances.txt)
# Times depend on the machine; the decisions and values do not.
set -u
MODE=$1; OUT=$(realpath -m "$2"); P=${3:-2}
mkdir -p "$OUT"
case "$MODE" in
    main)    CMD="python -m droscreen.testbed.pipeline {T} {S} {P} {N} {H} '$OUT/{T}_{S}_{P}_{N}_{H}_M250_full.csv' --support-size 250" ;;
    round0)  CMD="python -m droscreen.testbed.pipeline {T} {S} {P} {N} {H} '$OUT/{T}_{S}_{P}_{N}_{H}_M250_full.csv' --support-size 250 --round0" ;;
    ordered) CMD="python -m droscreen.testbed.ordered {T} {S} {P} {N} {H} '$OUT/{T}_{S}_{P}_{N}_{H}_M250_full.csv' 250" ;;
    *) echo "unknown mode $MODE"; exit 1 ;;
esac
RUN=$(mktemp -d); echo "Threads 1" > "$RUN/gurobi.env"
ROOT=$PWD
while read -r T S PP N H; do
    c=${CMD//\{T\}/$T}; c=${c//\{S\}/$S}; c=${c//\{P\}/$PP}; c=${c//\{N\}/$N}; c=${c//\{H\}/$H}
    echo "cd '$RUN' && uv run --project '$ROOT' --extra gurobi $c"
done < "${INSTANCES:-jobs/testbed_instances.txt}" | xargs -P "$P" -I{} sh -c "{} > /dev/null 2>&1"
