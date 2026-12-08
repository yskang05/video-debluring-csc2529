#!/bin/bash
# Submit the 256-crop training runs for the frames 3 / 7 graph (frames 5 were trained on another machine):
#   rgb, rgb_kinfilm, rgbd (blurred depth)  x  in 3, 7  x  seeds 10 13 17  = 18 train jobs (12 h each)
# rgbd_kinfilm in3/in7 already done (results/rgbd_kinfilm_depthblur_v2_in{3,7}_crop256_seed*).
# Usage (repo root): bash slurm/submit_c256_train.sh
# Env: VARIANTS="rgb rgb_kinfilm rgbd" INS="3 7" SEEDS="10 13 17" (defaults).
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p slurm/logs
for V in ${VARIANTS:-rgb rgb_kinfilm rgbd}; do
  for IN in ${INS:-3 7}; do
    for SEED in ${SEEDS:-10 13 17}; do
      tag=c256_${V}_in${IN}_s${SEED}_train
      echo "$tag: $(sbatch --parsable --job-name="$tag" slurm/c256.sbatch train "$V" "$IN" "$SEED")"
    done
  done
done
