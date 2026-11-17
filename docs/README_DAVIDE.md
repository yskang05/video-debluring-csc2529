# Training & evaluating DAVIDE (+ kinematics) on the LIBERO blur dataset

Handoff doc for an agent picking up the modelling part. Read in this order:
1. `CSC2529_Shengxiang_Yoonsu_Project_Proposal_final.pdf` — research questions (RQ1–4).
2. `datagen/README.md` — dataset layout and the kinematics `.npz` format.
3. This file.

**User preferences (from their global CLAUDE.md):** report results mostly as visualisations (images/videos/plots); keep text answers readable in 30–60 s.
**Compute rules:**
- **Hours-long jobs:** use the local RTX 3090 if it's under 80% utilisation and has enough RAM. Otherwise use `madagasgar` (`ssh -p 2233 owen@142.1.44.183`, RTX 6000 Ada); create your own folder `~/research/Barbados/<NAME>_YYYY-MM-DD` there and never write to other folders.
- **Day-long jobs:** use killarney (`ssh owensun@killarney.alliancecan.ca`, needs the user to approve Duo, so tell them first). Put files only in `~/projects/aip-florian7/owensun` or `/scratch/owensun`, read the Alliance docs on storage and Slurm before submitting, and end folder names with `_YYYY-MM-DD`.

---

## 0. What already exists

| path | what |
|---|---|
| `data/libero_blur_v1/` (26 GB) | 2240 train / 180 test clips, 256×256, translation-dominated blur (median rot 1.8 px / trans 9.9 px) |
| `data/libero_blur_v2/` (26 GB) | **same clips, same seeds** + random camera-mount rotational shake (0–5°, 2–12 Hz); rot 8.0 px / trans 9.9 px; 40% of frames rotation-dominated |
| `data/libero_blur_v*/meta_info_{train,test}.txt` | DAVIDE-format meta files (`clip n_frames (H,W,3) 00000000 1`) |
| `datagen/` | generator (`gen_libero_blur.py`), launcher (`run_all.py`), sanity viz (`viz_check.py`) |
| `third_party/DAVIDE-Benchmark/` | clone of https://github.com/germanftv/DAVIDE-Benckmark (commit de33946) — **unmodified so far** |
| `outputs/v1_test`, `outputs/v2_test` | dataset visualisations |

Per split folder: `gt/ blur/ depth/ depth_blur/ <clip>/00000000.png` + `kinematics/<clip>.npz`.
- RGB: uint8 PNG. Depth: **uint16 PNG in mm** (DAVIDE's reader already does `/1000` → metres).
- The test split uses scenes that never appear in training (KITCHEN_SCENE3/7, LIVING_ROOM_SCENE4, STUDY_SCENE3).
- Key kinematics fields per frame `t`:
  - `rel_twist[t]` (9×6): camera pose at 9 times inside the exposure, relative to the mid-exposure camera, as `[translation m, rotvec rad]`.
  - `exp_poses[t]` (9×4×4): absolute camera→world poses at those 9 times, OpenCV axes.
  - `K` (3×3) intrinsics, plus `cam_vel`, `qpos`, `qvel`.
  - `blur_px_rot` / `blur_px_trans`: per-frame blur size in px, for RQ3 binning.

## 1. Environment

```bash
# third_party/ is gitignored; if missing: git clone https://github.com/germanftv/DAVIDE-Benckmark.git third_party/DAVIDE-Benchmark
cd third_party/DAVIDE-Benchmark
conda env create -n davide -f env.yml      # py3.9, torch 1.13.1 + cu117
conda activate davide && pip install -e . && pip install lpips
```
- The RTX 3090 (sm_86) works with torch 1.13/cu117. On the **RTX 6000 Ada (sm_89)** use torch ≥2.0 with cu118+ instead; edit `env.yml` and check that `basicsr` still imports.
- Required env vars (configs use `${oc.env:...}`), for example:
  ```bash
  export DATASET_ROOT=$REPO/data/libero_blur_v1  EXPS_ROOT=$REPO/experiments  RESULTS_ROOT=$REPO/results
  ```
- Smoke test: build `ShiftNetPlus` from `options/experiments/E1_depth_impact/archs/shiftnet.yml` (plus `aux_data: [depth]`) and run a forward pass on `x=(1,5,3,256,256)`, `z=(1,5,1,256,256)`.

## 2. Data prep for DAVIDE

1. **LMDB.** `scripts/data_preparation/create_lmdb.py --dataset_path $DATASET_ROOT --n_thread 16` expects `$DATASET_ROOT/train/{gt,blur,depth}`, which matches our layout. It also tries to build `conf`, `mono_depth_sharp` and `mono_depth_blur`, which we don't have: comment those blocks out, and add one for `depth_blur` (`input_type='depth'`, `compress_level=0`).
   - Alternative: skip LMDB and use `io_backend: {type: disk}`. Frames are tiny (256²), so this may be fast enough.
2. **Validation split.** Hold out about 5% of *train* clips (whole clips) in a `meta_info_val_partition.txt` with lines `clip start_idx` (use start_idx 0).
   - ⚠️ `DavideTrainDataset` (line ~408) checks `clip not in val_partition`, where `val_partition` is a list of whole lines like `"clip 0"`. Validation clips are therefore probably **not** excluded from training. Verify, and fix it to compare against the first token.
3. **Depth normalisation.** DAVIDE defaults to `seq_abs_maxnorm` (relative depth). For kinematics + depth, prefer `abs_fixed-range` with something like `[0.02, 1.5]` m: metric depth is what makes translation blur predictable (blur ∝ 1/depth). Run both if time allows.
4. **Blurred-depth ablation.** No new code needed: point the `depth` dataroot (or LMDB) at `depth_blur/`.

## 3. Config changes vs. DAVIDE defaults

Start from `options/experiments/E1_depth_impact/{train,test}/defaults.yml` plus `archs/shiftnet.yml`, and write our own under `options/libero/`:
- `num_gpu: 1`, `use_local_scratch: false`; remove `resize` (DAVIDE frames are 1440×1920 and ours are 256²).
- Train crop `gt_patch_size: 192` or `256`. Val `center_crop.gt_patch_size: 256`. Test `size_patch_testing: 256`.
- `batch_size_per_gpu`: increase until memory is full (the DAVIDE value of 1 was for huge frames).
- Tune `num_seqs_per_video` and `total_epochs` so a run takes a few hours on one GPU. 2240 clips × ~69 frames is about 154k training windows.
- **Set `use_flip: false` and `use_rot: false` for all variants.** Flips and rotations change the geometry, so kinematics, intrinsics and per-pixel blur maps would no longer match the image unless you transform them consistently. Keep it off everywhere so the comparison is fair.
- `in_seq_length` / `out_seq_length`: DAVIDE uses e.g. 5/3. RQ2 sweeps 3, 5 and 7 input frames.

## 4. Adding kinematics (the actual contribution)

Data flow to extend:
1. `basicsr/data/davide_dataset.py` (`DavideTrainDataset/ValDataset/TestDataset.__getitem__`): load `kinematics/<clip>.npz` and gather the rows for the frame indices in the window; add `sample['kin']`.
2. `basicsr/models/davide_model.py` (`feed_data`, `get_inputs`, and the AMP `.half()` casting): pass `kin` through, gated by `aux_data` containing `'kin'`.
3. `basicsr/models/archs/shiftnet_arch.py` (`ShiftNetPlus._get_inputs`, `stage0`/`stage1`, `DepthFusionBlock`): add the fusion.

Variants to implement (all with the same backbone):

| id | inputs | how |
|---|---|---|
| A | RGB | `Shiftnet_baseRGB` (no aux) |
| B | RGB+D | DAVIDE `Shiftnet_RGBD` (`aux_data: [depth]`, DaT fusion) |
| C | RGB+K | `rel_twist` flattened (54-d) + exposure time → MLP → per-frame FiLM/SFT (scale, shift) on RGB features in stage 0 and 1. Optional cheaper variant: `cam_vel` (6-d) only |
| D | RGB+D+K | B + C |
| E | RGB+D+K, physics | precompute a **per-pixel blur trajectory**: back-project each pixel with depth + `K` at mid-exposure, re-project into the 9 sub-exposure poses, giving 9×2 = 18 displacement channels (zero at mid). Concatenate with depth as the "depth branch" input (`Cz = 1+18`) so DAVIDE's DaT fusion consumes it. Reference implementation of the projection: `blur_extent_px()` and `warp()` in `datagen/` |
| F | RGB+D_blur (+K) | same as B/D with `depth_blur` |

Notes for E:
- Compute the maps on the full 256² frame *before* cropping, then crop the maps together with the images (pixel positions depend on the crop).
- The scene is assumed static, so the maps are wrong on the gripper and grasped object. In v1 the gripper moves rigidly with the camera; in v2 the shake moves the camera relative to the gripper.

## 5. Training / testing commands

```bash
python basicsr/train.py --launcher none --opt options/libero/train_defaults.yml --opt options/libero/configs/<variant>.yml
python basicsr/test.py  --launcher none --opt options/libero/test_defaults.yml  --opt options/libero/configs/<variant>_test.yml
```
`test.py` writes per-clip/per-frame metric CSVs under `$RESULTS_ROOT`. Run each variant with ≥2 seeds (DAVIDE used 3).

## 6. Evaluation protocol

- **Metrics:** PSNR and SSIM (built into DAVIDE), plus LPIPS (`lpips` package, AlexNet) on the test split.
  - **Gripper mask:** the Panda fingers fill roughly the bottom 20% of every frame and are always sharp in v1, which inflates scores. Find the cut-off row, e.g. per-row mean |blur−gt| ≈ 0 on v1 test. Report metrics on the region above it as the main number, and full-frame as secondary.
- **RQ1 (modalities):** A–F on v1 and v2, as a table plus a bar plot.
- **RQ2 (temporal context):** `in_seq_length` 3/5/7 for A, B, D/E; plot PSNR gain over A vs. number of frames.
- **RQ3 (motion type):** bin test frames by `blur_px_rot / (blur_px_rot + blur_px_trans)` and by depth (near vs far); plot PSNR gain over A per bin. v2 is the main dataset for this (v1 has almost no rotation).
- **RQ4 (robustness, test-time only):**
  - Depth noise: multiplicative Gaussian noise plus holes.
  - Kinematics noise: Gaussian noise on `rel_twist`, or scaling it by 0.5–1.5×.
  - Sync error: shift the exposure window by ±k sub-steps. Approximate this by using a neighbouring frame's `rel_twist`, or by interpolating `exp_poses`.
  - Plot PSNR vs. noise level per variant.
- **Visual deliverables:** blur / pred-A / pred-E / GT strips for the same frames; side-by-side mp4s of test clips; error maps. Save them under `outputs/`.

## 7. Gotchas

- MuJoCo/LIBERO is only needed to regenerate data (`deblur` env, `export LIBERO_CONFIG_PATH=$REPO/.libero_cfg MUJOCO_GL=egl`). Training needs only the `davide` env.
- Don't overwrite `data/libero_blur_v*`. If you regenerate, write to a new `v3` folder.
- DAVIDE `test.py` with `use_TLC: true` wraps the model in `LocalShiftNetPlus`. Any new kinematics module must work in that wrapper too (check `tlc_utils.py` and `train_size`).
