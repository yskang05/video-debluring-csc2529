#!/bin/bash
# One job of one run, 256x256 crop (= full frame), dataset v2, batch 2, 25k iterations.
#   sbatch --job-name=<tag> slurm/c256.sbatch train <variant> <in_frames> <seed>   # train (resumes from the last checkpoint)
#   sbatch --job-name=<tag> slurm/c256.sbatch eval  <variant> <in_frames> <seed>   # evaluate net_g_latest.pth on v2 test
# variant: rgb | rgb_kinfilm | rgbd | rgbd_kinfilm (src/config/<variant>.yml). Depth variants use *blurred* depth.
# in_frames N -> N in / N-2 out. Run name (other machine's convention): <variant>_v2_in<N>_seed<S>_c256[_dblur].
#
# Measured for rgbd_kinfilm on an L40S: train 6 h (in3) / 8 h (in7), eval ~50 min (in3) / ~12 min (in7);
# the other variants are lighter. Peak GPU memory <= 31 GB (in7), host memory ~21 GB.
# Training is bound by one CPU thread (GPU ~30% busy, data loading ~0 s/it): more CPUs do not help.
#SBATCH --account=aip-florian7
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=slurm/logs/%x_%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
[[ -f src/train.py ]] || { echo "submit from the repo root" >&2; exit 1; }
MODE=${1:?usage: $0 train|eval <variant> <in_frames> <seed>}
VARIANT=${2:?variant}
IN=${3:?in_frames}
SEED=${4:?seed}
[[ -f src/config/$VARIANT.yml ]] || { echo "no src/config/$VARIANT.yml" >&2; exit 1; }

SETS=(dataset=v2 manual_seed=$SEED in_seq_length=$IN out_seq_length=$((IN - 2)) model_stride=1
      datasets.train.cropping.gt_patch_size=256)
NAME=${VARIANT}_v2_in${IN}_seed${SEED}_c256
if [[ $VARIANT == rgbd* ]]; then
  SETS+=(datasets.train.dataroots.depth=data/libero_blur_v2/train/depth_blur
         datasets.val.dataroots.depth=data/libero_blur_v2/test/depth_blur)
  NAME+=_dblur
fi
LATEST=results/$NAME/models/net_g_latest.pth   # written only when training has finished

source env.sh
# this account's W&B server (the key in ~/.netrc is stored for this host, not api.wandb.ai)
export WANDB_BASE_URL=${WANDB_BASE_URL:-https://api.forge.coreweave.com}
echo "[$(date)] $MODE $NAME on $(hostname), GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader)"

case $MODE in
  train)
    if [[ -f $LATEST ]]; then echo "training already finished ($LATEST)"; exit 0; fi
    python -m src.train --opt "src/config/$VARIANT.yml" --name "$NAME" --use_wandb --set "${SETS[@]}"
    ;;
  eval)
    [[ -f $LATEST ]] || { echo "training not finished: no $LATEST" >&2; exit 1; }
    if [[ -f results/$NAME/eval/results.txt ]]; then echo "already evaluated (results/$NAME/eval/results.txt)"; exit 0; fi
    python -m src.eval.run --opt "src/config/$VARIANT.yml" --set "${SETS[@]}" --datasets v2 \
      --ckpt_path "$LATEST" --output_dir "results/$NAME/eval"
    ;;
  *) echo "unknown mode $MODE" >&2; exit 1 ;;
esac
echo "[$(date)] done"
