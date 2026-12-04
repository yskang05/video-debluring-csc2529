#!/bin/bash
#SBATCH --account=aip-florian7
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=110G
#SBATCH --time=12:00:00
#SBATCH --output=/scratch/owensun/deblur_2026-11-17/logs/%x_%j.out
# Train one (variant, input length, seed) on v2, then final-test it. Edit W / --account / --output for your cluster.
# usage: sbatch --job-name=<name> --export=ALL,VARIANT=rgbd_kinfilm,IN=7,SEED=13 train_job.sh
W=/scratch/owensun/deblur_2026-11-17
source $W/jobs/common.sh train test
OUT=$((IN - 2)); NAME=${VARIANT}_v2_in${IN}_seed${SEED}${SUFFIX:-}
python -m src.train --opt src/config/$VARIANT.yml --name $NAME \
  --set dataset=v2 in_seq_length=$IN out_seq_length=$OUT model_stride=1 manual_seed=$SEED \
        datasets.train.num_worker_per_gpu=10 ${EXTRA:-}
# final test on the full v2 test clips -> results/$NAME/eval/{results.txt,per_frame_libero_blur_v2.csv}
# (DEPTH_DIR=depth_blur for the blurred-depth runs; the archived runs used the older src.test + src.eval.metrics,
#  which wrote the same metrics to results/$NAME/clean/per_frame.csv)
python -m src.eval.run --opt src/config/$VARIANT.yml --ckpt_path results/$NAME/models/net_g_latest.pth --name $NAME \
  --output_dir results/$NAME/eval --datasets data/libero_blur_v2/test --depth_dir ${DEPTH_DIR:-depth} \
  --set dataset=v2 in_seq_length=$IN out_seq_length=$OUT model_stride=1 manual_seed=$SEED ${EXTRA:-}
