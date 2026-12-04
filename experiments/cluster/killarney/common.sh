# Shared job setup (sourced by test_job.sh / train_job.sh).
# Extracts the needed dataset tars to node-local storage and builds a per-job working dir
#   $WD/{src -> code/src, data -> local extracted data, results -> $W/results}
# so the repo's relative paths (data/libero_blur_v2/..., results/...) work unchanged and jobs never collide.
set -euo pipefail
source /scratch/owensun/deblur_2026-11-17/jobs/env.sh
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
LOCAL=${SLURM_TMPDIR:-}
if [ -z "$LOCAL" ] || [ "$(df -BG --output=avail "$LOCAL" | tail -1 | tr -dc 0-9)" -lt 40 ]; then
  LOCAL=/dev/shm/deblur_$SLURM_JOB_ID; mkdir -p $LOCAL; trap "rm -rf $LOCAL" EXIT
fi
echo "local data dir: $LOCAL ($(df -h --output=avail $LOCAL | tail -1))"
mkdir -p $LOCAL/data
for part in "$@"; do
  t0=$(date +%s); tar xf $W/data/libero_blur_v2_${part}.tar -C $LOCAL/data; echo "extracted $part in $(( $(date +%s) - t0 ))s"
done
WD=$LOCAL/wd; mkdir -p $WD
ln -sfn $W/code/src $WD/src; ln -sfn $LOCAL/data $WD/data; ln -sfn $W/results $WD/results
cd $WD
