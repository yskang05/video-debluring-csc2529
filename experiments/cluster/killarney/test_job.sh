#!/bin/bash
#SBATCH --account=aip-florian7
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=3:00:00
#SBATCH --output=/scratch/owensun/deblur_2026-11-17/logs/%x_%j.out
# Final test of one trained run on the full v2 test clips (masked PSNR / SSIM / LPIPS) with src.eval.run.
# usage: sbatch --job-name=test_<run> --export=ALL,RUN=<results/<RUN>>,OPT=<config yml>[,SET="in_seq_length=7 out_seq_length=5"] test_job.sh
W=/scratch/owensun/deblur_2026-11-17
source $W/jobs/common.sh test
python -m src.eval.run --opt $OPT --ckpt_path results/$RUN/models/net_g_latest.pth --name $RUN \
  --output_dir results/$RUN/eval --datasets data/libero_blur_v2/test --depth_dir ${DEPTH_DIR:-depth} --set ${SET:-}
[ "${WITH_BLUR:-0}" = 1 ] && python -m src.eval.run --compute_baseline_metrics --datasets data/libero_blur_v2/test \
  --output_dir results/blur_input/eval || true
