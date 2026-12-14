#!/bin/bash
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --job-name=testbed
#SBATCH --output=logs/testbed/%x_%A_%a.out
# SLURM array job for the facility test bed, one line of $INSTANCES per task (run from the repository root):
#   <class T1..T4> <size medium|large> <path> <N> <h_rel>
# MODE=main     tests, reference robust solve, DDS bounds          -> results/testbed/$TAG (paper: main)
# MODE=round0   the same with the ordered-cost round under p_bar   -> paper: round0
# MODE=ordered  the ordered-cost test alone                         -> paper: ordered
# All runs of the paper: support of M = 250 points, Gurobi with one thread, nodes of one type
# (Intel Xeon Gold 6326). Example:
#   mkdir -p logs/testbed && MODE=main TAG=main sbatch --array=1-320%64 --time=04:00:00 --mem=8G \
#     --export=ALL jobs/testbed.sbatch
set -euo pipefail
INSTANCES=${INSTANCES:-jobs/testbed_instances.txt}
MODE=${MODE:-main}
TAG=${TAG:-$MODE}
export GRB_LICENSE_FILE=${GRB_LICENSE_FILE:-$HOME/gurobi.lic}
read -r T SIZE P N H < <(sed -n "${SLURM_ARRAY_TASK_ID}p" "$INSTANCES")
OUT=$PWD/results/testbed/$TAG/${T}_${SIZE}_${P}_${N}_${H}_M250_full.csv
mkdir -p "$(dirname "$OUT")"
rm -f "$OUT"
echo "host $(hostname)  task $T $SIZE $P $N $H mode $MODE"
case "$MODE" in
    main)    uv run --extra gurobi python -m droscreen.testbed.pipeline "$T" "$SIZE" "$P" "$N" "$H" "$OUT" \
                 --support-size 250 ;;
    round0)  uv run --extra gurobi python -m droscreen.testbed.pipeline "$T" "$SIZE" "$P" "$N" "$H" "$OUT" \
                 --support-size 250 --round0 ;;
    ordered) uv run --extra gurobi python -m droscreen.testbed.ordered "$T" "$SIZE" "$P" "$N" "$H" "$OUT" 250 ;;
    *) echo "unknown MODE $MODE"; exit 1 ;;
esac
