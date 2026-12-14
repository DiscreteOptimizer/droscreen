#!/bin/bash
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --job-name=uc
#SBATCH --output=logs/uc/%x_%A_%a.out
# SLURM array job, one line of $INSTANCES per task (run from the repository root after external/azema/setup.sh):
#   <system> <set> <rho> <S> <batch> <time limit per solve> <error scale> <rule> <rounds> <polish>
#   [<DDS iterations> <MIP gap in percent>]
# system in {6bus, 118}; set in {KL, AVAR}; rule alt (worst law of the newest candidate) or kelley (restricted
# master, AVaR); polish fix = fourth round with the commitment of x_hat fixed.
# Result: results/unit_commitment/$TAG/<system>_<set>_<rho>_<S>_<batch>_f<scale>_<rule>_k<rounds>_<polish>
#         [_dds<iterations>_gap<gap>].csv
# The paper used nodes of one type (Intel Xeon Gold 6326), one core per run; example:
#   mkdir -p logs/uc && INSTANCES=external/azema/instances_ieee118.txt TAG=ieee118 \
#     sbatch --array=1-162%64 --time=12:00:00 --mem=16G --export=ALL external/azema/job.sbatch
set -euo pipefail
INSTANCES=${INSTANCES:-external/azema/instances_ieee118.txt}
TAG=${TAG:-ieee118}
. external/azema/env.sh
read -r SYS SET RHO S B TL FORCE RULE ITERS POLISH DDS GAPP < <(sed -n "${SLURM_ARRAY_TASK_ID}p" "$INSTANCES")
SUFFIX="_f${FORCE}_${RULE}_k${ITERS}_${POLISH}"
[ -n "${DDS:-}" ] && SUFFIX="${SUFFIX}_dds${DDS}"
[ -n "${GAPP:-}" ] && { SUFFIX="${SUFFIX}_gap${GAPP}"; export AZ_GAP=$GAPP; }
DDS=${DDS:-0}
OUT=$PWD/results/unit_commitment/$TAG/${SYS}_${SET}_${RHO}_${S}_${B}${SUFFIX}.csv
mkdir -p "$(dirname "$OUT")"
rm -f "$OUT"
SCRIPT=$PWD/external/azema/screen_uc.jl
cd "$AZ_REPO"
echo "host $(hostname)  task $SYS $SET $RHO $S $B $TL $FORCE $RULE $ITERS $POLISH dds $DDS gap ${AZ_GAP:-default}"
"$JULIA" --project=. "$SCRIPT" "$SYS" "$SET" "$RHO" "$S" "$B" "$TL" "$OUT" "$FORCE" "$RULE" "$ITERS" "$POLISH" "$DDS" \
    2>&1 | grep -v "^Set parameter"
