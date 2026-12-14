#!/bin/bash
# Runs the tests and the S-NBD reference on all 26 instances on one machine, two runs at a time, Gurobi with
# one thread. Usage (repository root, after external/liu/setup.sh): bash external/liu/run_local.sh <outdir>
set -u
OUT=$(realpath "$1"); mkdir -p "$OUT/logs"
HERE=$(cd "$(dirname "$0")" && pwd)
export LIU_REPO=${LIU_REPO:-$HERE/upstream}
RUN=$(mktemp -d); echo "Threads 1" > "$RUN/gurobi.env"
cd "$RUN"
while read -r MODE NAME _; do
    if [ "$MODE" = screen ]; then echo "uv run --project '$HERE' python '$HERE/screen.py' $NAME 3 '$OUT/screen_$NAME.csv' 3600"
    else echo "uv run --project '$HERE' python '$HERE/run_snbd.py' $NAME '$OUT/snbd_$NAME.csv'"; fi
done < "$HERE/instances.txt" | xargs -P 2 -I{} sh -c "{} >> '$OUT/logs/run.log' 2>&1"
