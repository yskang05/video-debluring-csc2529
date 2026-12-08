#!/bin/bash
# Evaluate every 256-crop run of slurm/submit_c256_train.sh in one job (net_g_latest.pth on the v2 test set).
# Runs that are already evaluated are skipped; a failing run does not stop the others (listed at the end).
# Measured eval time per run: ~50 min with 3 frames (1 output frame per window), ~12 min with 7 frames
#   -> 9 x 50 + 9 x 12 min = ~9 h for the 18 runs, hence 12 h.
#   sbatch --dependency=afterany:<train job ids> slurm/eval_c256_all.sbatch
# Env: VARIANTS="rgb rgb_kinfilm rgbd" INS="3 7" SEEDS="10 13 17" (defaults).
#SBATCH --job-name=c256_eval_all
#SBATCH --account=aip-florian7
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --output=slurm/logs/%x_%j.out

cd "${SLURM_SUBMIT_DIR:-$PWD}"
failed=()
for V in ${VARIANTS:-rgb rgb_kinfilm rgbd}; do
  for IN in ${INS:-3 7}; do
    for SEED in ${SEEDS:-10 13 17}; do
      bash slurm/c256.sbatch eval "$V" "$IN" "$SEED" || failed+=("$V in$IN seed$SEED")
    done
  done
done
if (( ${#failed[@]} )); then printf 'FAILED: %s\n' "${failed[@]}"; exit 1; fi
echo "all evaluated"
