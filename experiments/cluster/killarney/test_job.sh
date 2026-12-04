#!/bin/bash
#SBATCH --account=aip-florian7
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=3:00:00
#SBATCH --output=/scratch/owensun/deblur_2026-11-17/logs/%x_%j.out
# Final test of one trained run: full test clips (src.test) + masked PSNR/SSIM/LPIPS (src.eval.metrics).
# usage: sbatch --job-name=test_<run> --export=ALL,RUN=<results/<RUN>>,OPT=<config yml> test_job.sh
W=/scratch/owensun/deblur_2026-11-17
source $W/jobs/common.sh test
[ -f results/$RUN/clean/psnr_quick.csv ] || python -m src.test --opt $OPT --ckpt_path results/$RUN/models/net_g_latest.pth --name $RUN --tag clean
python -m src.eval.metrics results/$RUN/clean --overwrite
[ "${WITH_BLUR:-0}" = 1 ] && python -m src.eval.metrics blur:v2 --overwrite || true
