#!/bin/bash
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --job-name=liu
#SBATCH --output=logs/liu/%x_%A_%a.out
# SLURM array job, one line of $INSTANCES per task (run from the repository root after external/liu/setup.sh):
#   <mode> <instance> [<Gurobi parameter> <value>],  mode in {screen, snbd, enum, dds}
#   screen  the tests (screen.py), overall limit 3600 s
#   snbd    the authors' S-NBD algorithm, unchanged, limit 3600 s (run_snbd.py)
#   enum    Section 6.1 with one state: DRP by enumeration of all 2^10 designs (screen_sec61.py)
#   dds     upper bound on DDS by the restricted master; line: dds <instance> <DRP lower bound> <designs...>
# Result: results/facility_location/$TAG/<mode>_<instance>[_<parameter><value>].csv. Gurobi runs with one thread.
# The paper used nodes of one type (Intel Xeon Gold 6326) and a job limit of 4 h; example:
#   mkdir -p logs/liu && INSTANCES=external/liu/instances.txt TAG=main \
#     sbatch --array=1-52%30 --time=04:00:00 --mem=16G --export=ALL external/liu/job.sbatch
set -euo pipefail
INSTANCES=${INSTANCES:-external/liu/instances.txt}
TAG=${TAG:-main}
ROOT=$PWD
export GRB_LICENSE_FILE=${GRB_LICENSE_FILE:-$HOME/gurobi.lic}
PROJ=$ROOT/external/liu
export LIU_REPO=${LIU_REPO:-$PROJ/upstream}
read -r MODE NAME GPARAM GVALUE < <(sed -n "${SLURM_ARRAY_TASK_ID}p" "$INSTANCES")
if [ "$MODE" = dds ] || [ "$MODE" = enum ]; then GPARAM=""; GVALUE=""; fi
OUT=$ROOT/results/facility_location/$TAG/${MODE}_${NAME}${GPARAM:+_$GPARAM$GVALUE}.csv
mkdir -p "$(dirname "$OUT")"
rm -f "$OUT"
RUN=$(mktemp -d); echo "Threads 1" > "$RUN/gurobi.env"; cd "$RUN"
# optional Gurobi parameter for all solves of this task (documented fallback for numerical failures)
[ -n "${GPARAM:-}" ] && echo "$GPARAM $GVALUE" >> "$RUN/gurobi.env"
echo "host $(hostname)  task $MODE $NAME"
if [ "$MODE" = screen ]; then
    uv run --project "$PROJ" python "$PROJ/screen.py" "$NAME" 3 "$OUT" 3600
elif [ "$MODE" = enum ]; then
    uv run --project "$PROJ" python "$PROJ/screen_sec61.py" "$LIU_REPO" 3 "$OUT" 1
elif [ "$MODE" = dds ]; then
    read -r _ _ DRP_LO DESIGNS < <(sed -n "${SLURM_ARRAY_TASK_ID}p" "$ROOT/$INSTANCES")
    uv run --project "$PROJ" python "$PROJ/dds_liu.py" "$NAME" "$DRP_LO" $DESIGNS | tee "${OUT%.csv}.log"
    grep "^RESULT" "${OUT%.csv}.log" > "$OUT"
else
    uv run --project "$PROJ" python "$PROJ/run_snbd.py" "$NAME" "$OUT"
fi
