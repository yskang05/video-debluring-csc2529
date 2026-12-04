#!/bin/bash
# Unseen-scene (Isaac Sim) eval of the full-frame (256) in5 checkpoints on the local 3090.
# Models: rgbd_kinfilm (main), rgbd_kinfilm_dblur (blurred depth, train+test), rgb (reference); seeds 13/10/17;
# full-frame (256) training first, then the 192-crop runs (no 192 blurred-depth model was trained).
# Checkpoints are copied from Killarney into outputs/isaac_eval/ckpt/<run>/net_g_latest.pth.
# The blurred-depth runs read <dataset>/depth_blur via --depth_dir depth_blur.
# Output: outputs/isaac_eval/<run>/results.txt and per_frame_<dataset>.csv
set -u
cd "$(dirname "$0")/../.."
source experiments/scripts/env_local.sh   # conda env + CUDA paths; edit for your machine
O=outputs/isaac_eval
SETS="isaac_kitchen_with_orange_v2 isaac_lightwheel_toyroom_v2 isaaclab_stack_v2"
SHARP=""
for s in $SETS; do SHARP="$SHARP data/$s/test"; done
mkdir -p $O/logs
[ -f $O/blur_input/results.txt ] || python -m src.eval.run --compute_baseline_metrics --datasets $SHARP \
  --output_dir $O/blur_input > $O/logs/blur_input.log 2>&1 || echo "FAILED blur_input"
ev() {  # variant run datasets [extra]
  local v=$1 r=$2 ds=$3; shift 3
  local ck=$O/ckpt/$r/net_g_latest.pth
  [ -f $ck ] || { echo "skip $r (no ckpt)"; return; }
  [ -f $O/$r/results.txt ] && [ $(wc -l < $O/$r/results.txt) -ge 4 ] && return
  echo "$(date +%T) $r"
  python -m src.eval.run --opt src/config/$v.yml --ckpt_path $ck --name $r --output_dir $O/$r --datasets $ds "$@" \
    --set in_seq_length=5 out_seq_length=3 model_stride=1 > $O/logs/$r.log 2>&1 || echo "FAILED $r"
}
for s in 13 10 17; do
  F=""; [ $s = 13 ] && F=--save_frames
  ev rgbd_kinfilm rgbd_kinfilm_v2_in5_seed${s}_c256 "$SHARP" $F
  ev rgbd_kinfilm rgbd_kinfilm_v2_in5_seed${s}_c256_dblur "$SHARP" $F --depth_dir depth_blur
  ev rgb rgb_v2_in5_seed${s}_c256 "$SHARP" $F
done
for s in 13 10 17; do
  F=""; [ $s = 13 ] && F=--save_frames
  ev rgbd_kinfilm rgbd_kinfilm_v2_in5_seed${s} "$SHARP" $F
  ev rgb rgb_v2_in5_seed${s} "$SHARP" $F
done
echo "$(date +%T) all done"
