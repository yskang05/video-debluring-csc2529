#!/bin/bash
# Unseen-scene (Isaac Sim) eval of the full-frame (256) in5 checkpoints on the local 3090.
# Models: rgbd_kinfilm (main), rgbd_kinfilm_dblur (blurred depth, train+test), rgb (reference); seeds 13/10/17;
# full-frame (256) training first, then the 192-crop runs (no 192 blurred-depth model was trained).
# Checkpoints are copied from Killarney into outputs/isaac_eval/ckpt/<run>/net_g_latest.pth.
# src.eval.run rebuilds the val dataroots as <dataset>/<key>, so a --set override of the depth path is ignored;
# the blurred-depth runs therefore use symlinked dataset folders whose depth/ points at depth_blur/.
# Output: outputs/isaac_eval/<run>/results.txt and per_frame_<dataset>.csv
set -u
cd /home/owen/courses/csc2529/video-debluring-csc2529
source ~/miniconda3/etc/profile.d/conda.sh && conda activate davide_owen
export CUDA_HOME=/usr/local/cuda-12.6 PATH=/usr/local/cuda-12.6/bin:$PATH TORCH_CUDA_ARCH_LIST=8.6
export TORCH_EXTENSIONS_DIR=$HOME/.cache/torch_extensions_davide PYTHONPATH=$PWD:$PWD/third_party/DAVIDE-Benchmark
O=outputs/isaac_eval
SETS="isaac_kitchen_with_orange_v2 isaac_lightwheel_toyroom_v2 isaaclab_stack_v2"
SHARP=""; BLUR=""
for s in $SETS; do
  SHARP="$SHARP data/$s/test"
  d=$O/data_dblur/${s}_dblur/test; mkdir -p $d
  for k in gt blur kinematics; do ln -sfn $PWD/data/$s/test/$k $d/$k; done
  ln -sfn $PWD/data/$s/test/depth_blur $d/depth; ln -sfn $PWD/data/$s/meta_info_test.txt $d/meta_info_test.txt
  BLUR="$BLUR $d"
done
mkdir -p $O/logs
[ -f $O/blur_input/results.txt ] || python -m src.eval.run --compute_baseline_metrics --datasets $SHARP \
  --output_dir $O/blur_input > $O/logs/blur_input.log 2>&1 || echo "FAILED blur_input"
ev() {  # variant run datasets [extra]
  local v=$1 r=$2 ds=$3; shift 3
  local ck=$O/ckpt/$r/net_g_latest.pth
  [ -f $ck ] || { echo "skip $r (no ckpt)"; return; }
  [ -f $O/$r/results.txt ] && [ $(wc -l < $O/$r/results.txt) -ge 4 ] && return
  echo "$(date +%T) $r"
  python -m src.eval.run --opt src/config/$v.yml --ckpt_path $ck --name $r --output_dir $O/$r --datasets $ds \
    --set in_seq_length=5 out_seq_length=3 model_stride=1 "$@" > $O/logs/$r.log 2>&1 || echo "FAILED $r"
}
for s in 13 10 17; do
  F=""; [ $s = 13 ] && F=--save_frames
  ev rgbd_kinfilm rgbd_kinfilm_v2_in5_seed${s}_c256 "$SHARP" $F
  ev rgbd_kinfilm rgbd_kinfilm_v2_in5_seed${s}_c256_dblur "$BLUR" $F
  ev rgb rgb_v2_in5_seed${s}_c256 "$SHARP" $F
done
for s in 13 10 17; do
  F=""; [ $s = 13 ] && F=--save_frames
  ev rgbd_kinfilm rgbd_kinfilm_v2_in5_seed${s} "$SHARP" $F
  ev rgb rgb_v2_in5_seed${s} "$SHARP" $F
done
echo "$(date +%T) all done"
