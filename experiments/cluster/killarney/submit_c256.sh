#!/bin/bash
# Submit the 256x256 (full-frame) training sweep + blurred-depth ablation (2026-11-20).
cd /scratch/owensun/deblur_2026-11-17/jobs
X=--exclude=kn101,kn111,kn116,kn123,kn007
C256="datasets.train.cropping.gt_patch_size=256"
DB="datasets.train.dataroots.depth=data/libero_blur_v2/train/depth_blur datasets.val.dataroots.depth=data/libero_blur_v2/test/depth_blur"
for V in rgb rgbd rgb_kinfilm rgbd_kinfilm; do for I in 3 5 7; do for S in 13 10 17; do
  sbatch --parsable $X --job-name=${V}_in${I}_s${S}_c256 --export=ALL,VARIANT=$V,IN=$I,SEED=$S,SUFFIX=_c256,EXTRA="$C256" train_job.sh
done; done; done
for V in rgbd rgbd_kinfilm; do for S in 13 10 17; do
  sbatch --parsable $X --job-name=${V}_in5_s${S}_c256_dblur --export=ALL,VARIANT=$V,IN=5,SEED=$S,SUFFIX=_c256_dblur,DEPTH_DIR=depth_blur,EXTRA="$C256 $DB" train_job.sh
done; done
