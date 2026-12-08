#!/bin/bash
# Submit the RGB-D-K blurred-depth 256-crop runs: per run one train job, then one eval job once it ends.
#   3 frames: train 24 h, eval 6 h        7 frames: train 16 h, eval 3 h
# Usage (repo root):
#   bash slurm/submit_rgbdk_depthblur_256.sh          # experiment 1 (3 frames) and 2 (7 frames), seeds 10 13 17
#   bash slurm/submit_rgbdk_depthblur_256.sh 3        # experiment 1 only
#   bash slurm/submit_rgbdk_depthblur_256.sh 7        # experiment 2 only
# Env: SEEDS="10 13 17" (default).
# If a train job hits its limit, its eval stops with "training not finished": resubmit train (it resumes), then eval.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p slurm/logs
SCRIPT=slurm/rgbdk_depthblur_256.sbatch
INS=("$@"); [[ ${#INS[@]} -gt 0 ]] || INS=(3 7)

for IN in "${INS[@]}"; do
  case $IN in
    3) TRAIN_TIME=24:00:00; EVAL_TIME=6:00:00 ;;
    7) TRAIN_TIME=16:00:00; EVAL_TIME=3:00:00 ;;
    *) echo "in_frames must be 3 or 7" >&2; exit 1 ;;
  esac
  for SEED in ${SEEDS:-10 13 17}; do
    tag=rgbdk_db256_in${IN}_s${SEED}
    tid=$(sbatch --parsable --time=$TRAIN_TIME --job-name="${tag}_train" $SCRIPT train "$IN" "$SEED")
    eid=$(sbatch --parsable --dependency=afterany:$tid --time=$EVAL_TIME --job-name="${tag}_eval" $SCRIPT eval "$IN" "$SEED")
    echo "$tag: train $tid ($TRAIN_TIME), eval $eid ($EVAL_TIME)"
  done
done
