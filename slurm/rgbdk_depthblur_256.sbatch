#!/bin/bash
# One job of one run: RGB-D-K (rgbd_kinfilm) with *blurred* depth, 256x256 crop (= full frame), dataset v2.
#   sbatch --time=24:00:00 slurm/rgbdk_depthblur_256.sbatch train <in_frames> <seed>  # train (resumes from the last checkpoint)
#   sbatch --time=6:00:00  slurm/rgbdk_depthblur_256.sbatch eval  <in_frames> <seed>  # evaluate net_g_latest.pth on v2 test
# Normally submitted by slurm/submit_rgbdk_depthblur_256.sh, which chains train -> eval per run.
# in_frames 3 -> 3 in / 1 out, 7 -> 7 in / 5 out. Results: results/<name>/ (eval: results/<name>/eval/results.txt).
#
# Time per run (measured on an L40S, crop 256, batch 2, peak GPU memory 13 GB in3 / 31 GB in7):
#   in3: train ~11-12 h (1.6 s/it) + in-training val ~6 h (10 x ~36 min) = ~17 h -> 24 h job; final eval ~4 h -> 6 h job
#   in7: train ~12.5 h (1.8 s/it) + in-training val ~1.5 h             = ~14 h -> 16 h job; final eval ~1 h -> 3 h job
# Checkpoints every 5000 iterations (config default), so a job that hits its limit loses at most ~2.5 h.
# Training is bound by one CPU thread (GPU ~30% busy, data loading ~0 s/it): more CPUs do not help.
# 6 CPUs = main process + 4 loader workers + 1 spare; host memory peaks at ~21 GB (in7), hence 32G.
#SBATCH --account=aip-florian7
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --output=slurm/logs/%x_%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
[[ -f src/train.py ]] || { echo "submit from the repo root" >&2; exit 1; }
MODE=${1:?usage: $0 train|eval <in_frames> <seed>}
IN=${2:?in_frames}
SEED=${3:?seed}
OUT=$((IN - 2))
NAME=rgbd_kinfilm_depthblur_v2_in${IN}_crop256_seed${SEED}   # crop in the name: no clash with 192-crop runs
LATEST=results/$NAME/models/net_g_latest.pth                   # written only when training has finished

SETS=(
  variant=rgbd_kinfilm_depthblur dataset=v2 manual_seed=$SEED
  in_seq_length=$IN out_seq_length=$OUT model_stride=1
  datasets.train.cropping.gt_patch_size=256
  datasets.train.dataroots.depth=data/libero_blur_v2/train/depth_blur
  datasets.val.dataroots.depth=data/libero_blur_v2/test/depth_blur
)

source env.sh
# this account's W&B server (the key in ~/.netrc is stored for this host, not api.wandb.ai)
export WANDB_BASE_URL=${WANDB_BASE_URL:-https://api.forge.coreweave.com}
echo "[$(date)] $MODE $NAME on $(hostname), GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader)"

case $MODE in
  train)
    if [[ -f $LATEST ]]; then echo "training already finished ($LATEST)"; exit 0; fi
    python -m src.train --opt src/config/rgbd_kinfilm.yml --name "$NAME" --use_wandb \
      --set "${SETS[@]}"
    ;;
  eval)
    if [[ ! -f $LATEST ]]; then
      echo "training not finished: no $LATEST. Submit another train job, then eval." >&2; exit 1
    fi
    python -m src.eval.run --opt src/config/rgbd_kinfilm.yml --set "${SETS[@]}" --datasets v2 \
      --ckpt_path "$LATEST" --output_dir "results/$NAME/eval"
    ;;
  *) echo "unknown mode $MODE" >&2; exit 1 ;;
esac
echo "[$(date)] done"
