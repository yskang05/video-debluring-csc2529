#!/bin/bash
# RQ4 robustness + qualitative frames, test-only on the local 3090, using the teammate's in5 seed-13 v2 checkpoints.
# Perturbation levels follow README.md "Robustness". Each eval -> outputs/robustness/<run>/<tag>/per_frame_v2.csv
set -u
cd /home/owen/courses/csc2529/video-debluring-csc2529
source ~/miniconda3/etc/profile.d/conda.sh && conda activate davide_owen
export CUDA_HOME=/usr/local/cuda-12.6 PATH=/usr/local/cuda-12.6/bin:$PATH TORCH_CUDA_ARCH_LIST=8.6
export TORCH_EXTENSIONS_DIR=$HOME/.cache/torch_extensions_davide PYTHONPATH=$PWD:$PWD/third_party/DAVIDE-Benchmark
O=outputs/robustness
declare -A RUN=([rgb]=rgb_data-v2_in-5frames [rgbd]=rgb-d_data-v2_in-5frames [rgb_kinfilm]=rgb-k_data-v2_in-5frames [rgbd_kinfilm]=rgbd-k_data-v2_in-5frames)
ev() {  # variant tag [--set ...] [--save_frames]
  local v=$1 t=$2; shift 2; local r=${RUN[$v]}
  [ -f $O/$r/$t/per_frame_v2.csv ] && return
  echo "$(date +%T) $r $t"
  python -m src.eval.run --opt src/config/$v.yml --ckpt_path results/$r/models/net_g_latest.pth --name $r \
    --output_dir $O/$r/$t --datasets v2 "$@" > $O/logs/${r}_$t.log 2>&1 || echo "FAILED $r $t"
}
mkdir -p $O/logs
# clean, with frames for the qualitative figures (also the 3090 baseline for the perturbation deltas)
for v in rgb rgb_kinfilm rgbd rgbd_kinfilm; do ev $v clean --save_frames; done
for v in rgb_kinfilm rgbd_kinfilm; do
  for x in 0.5 1 2; do ev $v kin_noise$x --set datasets.val.perturb.kinematics.noise_std=$x; done
  for x in 0 0.5 1.5; do ev $v kin_scale$x --set datasets.val.perturb.kinematics.scale=$x; done
  for x in 1 2 4; do ev $v kin_sync$x --set datasets.val.perturb.kinematics.sync_shift=$x; done
done
for v in rgbd rgbd_kinfilm; do
  for x in 0.05 0.1 0.2; do ev $v depth_noise$x --set datasets.val.perturb.depth.noise_std=$x; done
  for x in 0.1 0.3 0.5; do ev $v depth_holes$x --set datasets.val.perturb.depth.hole_frac=$x; done
  ev $v depth_blurred --set datasets.val.dataroots.depth=data/libero_blur_v2/test/depth_blur
done
echo "$(date +%T) ALL DONE"
