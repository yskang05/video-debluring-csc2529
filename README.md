# Does depth + camera motion help video deblurring?

Compares RGB-only, +depth, +kinematics and +both variants of DAVIDE (ShiftNet+) on a blurred LIBERO dataset.
Research questions: see `docs/CSC2529_Shengxiang_Yoonsu_Project_Proposal_final.pdf`.

## 1. Requirements

- Linux, NVIDIA GPU (developed on an RTX 3090, sm_86), conda
- Python 3.9, PyTorch 1.13.1 + CUDA 11.7 (set up by DAVIDE's `env.yml`)
- `nvcc` 11.7 and gcc 11 (both installed in the env below; the system gcc is too new)

## 2. Setup

```bash
git clone <this repo> && cd video-debluring-csc2529

# DAVIDE
git clone https://github.com/germanftv/DAVIDE-Benckmark.git third_party/DAVIDE-Benchmark
git -C third_party/DAVIDE-Benchmark checkout de33946

# conda env named `davide` (python 3.9, torch 1.13.1, cu117)
cd third_party/DAVIDE-Benchmark
conda env create -n davide -f env.yml
conda activate davide
pip install -e .                  # installs basicsr
pip install lpips wandb           # metrics + logging
conda install -c nvidia/label/cuda-11.7.1 cuda-nvcc=11.7
conda install -c conda-forge gcc_linux-64=11.4 gxx_linux-64=11.4
cd ../..
```

- `wandb login` once if you will train with `--use_wandb`.


## 3. Data

`data/` is gitignored. The code expects `data/libero_blur_v1/` and `data/libero_blur_v2/`, each with `train/` and `test/` (`gt/ blur/ depth/ depth_blur/ kinematics/`) and `meta_info_{train,test}.txt`.

To regenerate it (needs MuJoCo/LIBERO in `third_party/LIBERO`, env `deblur`; see `datagen/README.md` for the layout):
```bash
export LIBERO_CONFIG_PATH=$PWD/.libero_cfg MUJOCO_GL=egl
python datagen/download_slim.py data/libero_slim libero_spatial libero_object libero_goal libero_10 libero_90
python datagen/run_all.py --src data/libero_slim --out data/libero_blur_v1 --workers 16
```
v2 adds camera-mount rotational shake to the same clips; see `datagen/README.md` / `docs/README_DAVIDE.md`.

## 4. Run

Always from the repo root, in `tmux`, with the build environment above active.

### Train
```bash
python -m src.train --opt src/config/rgb.yml --use_wandb              # -> results/rgb_v2_in5_seed13/
python -m src.train --opt src/config/rgbd_kinfilm.yml --name rgbd_kinfilm_v1 --set dataset=v1
```
- Variants: `rgb`, `rgbd`, `rgb_kinfilm`, `rgbd_kinfilm` (`src/config/<variant>.yml`, each self-contained).
- Defaults: dataset v2, seed 13, 5 frames in / 3 out, 192 crop, batch 2, 25k iterations (~3.3 h for rgb*, ~4.5 h for rgbd* on a 3090). Run one at a time.
- `--name <name>` sets the run folder `results/<name>/`; default `<variant>_<dataset>_in<N>_seed<S>`.
- `--set key=value ...` overrides any config key (nested ok), e.g. `--set dataset=v1 in_seq_length=7 out_seq_length=5`.
- `--use_wandb` logs to project `csc2529-kinematics-deblur` (run `wandb login` once).
- An interrupted run resumes when you re-run the same command. Every launch saves its resolved config to `results/<name>/config_<time>.yml` (re-run with `--opt <that file>`).
- Always report the **last** checkpoint (`net_g_latest.pth`), never `net_g_best.pth`.

### Evaluate
```bash
python -m src.eval.run --opt src/config/rgb.yml \
    --ckpt_path results/rgb_v2_in5_seed13/models/net_g_latest.pth --output_dir results/rgb_v2_in5_seed13/eval --datasets data/libero_blur_v2/test
python -m src.eval.run --compute_baseline_metrics --output_dir results/blur_input/eval     # blurred input as a reference
```
- Pass the same `--opt` / `--set` as in training. `--datasets` takes folders that hold `gt/ blur/ depth/ kinematics/` (default `data/libero_blur_v1/test data/libero_blur_v2/test`; cross-dataset evaluation allowed); anything else stops with an error. The clip list `meta_info_test.txt` is read from that folder or its parent.
- Writes to `--output_dir`, with `<d>` = dataset name (e.g. `libero_blur_v2`): `per_frame_<d>.csv`, `results.txt` (mean PSNR / SSIM / LPIPS per dataset), `config_<d>.yml`.
- `--save_frames` also keeps the restored PNGs in `<output_dir>/frames_<d>/` (needed for the visuals below).
- **Main metric:** `psnr_masked` (rows 0-175, above the gripper). The blurred input already scores 28.6 dB on v2, so a model has to beat that.

### Robustness (RQ4, test only, no retraining)
Add perturbations with `--set` and give each its own `--output_dir`:
```bash
python -m src.eval.run --opt src/config/rgb_kinfilm.yml --datasets data/libero_blur_v2/test \
    --ckpt_path results/rgb_kinfilm_v2_in5_seed13/models/net_g_latest.pth \
    --output_dir results/rgb_kinfilm_v2_in5_seed13/eval_kin_noise1 \
    --set datasets.val.perturb.kinematics.noise_std=1
```

| key under `datasets.val.perturb.` | levels | variants |
|---|---|---|
| `kinematics.noise_std` (cm / deg) | 0.5, 1, 2 | `rgb_kinfilm`, `rgbd_kinfilm` |
| `kinematics.scale` | 0, 0.5, 1.5 | `rgb_kinfilm`, `rgbd_kinfilm` |
| `kinematics.sync_shift` (frames) | 1, 2, 4 | `rgb_kinfilm`, `rgbd_kinfilm` |
| `depth.noise_std` (relative) | 0.05, 0.1, 0.2 | `rgbd`, `rgbd_kinfilm` |
| `depth.hole_frac` | 0.1, 0.3, 0.5 | `rgbd`, `rgbd_kinfilm` |

### Unseen scenes (Isaac Sim, test only, no retraining)
Extra test sets rendered with Isaac Sim's RTX renderer, using the same camera and blur recipe as LIBERO (20 fps, 2 ms substeps averaged in linear space, Franka hand in view). Pass their folders to `--datasets`:

| folder (`--datasets`) | scene | motion | clips × frames |
|---|---|---|---|
| `data/isaac_kitchen_with_orange_v{1,2}/test` | LeIsaac *Kitchen with Orange* | LIBERO test trajectories (20 of 180) | 20 × 1144 |
| `data/isaac_lightwheel_toyroom_v{1,2}/test` | LeIsaac *Lightwheel Toyroom* | the same 20 LIBERO trajectories | 20 × 1144 |
| `data/isaaclab_stack_v{1,2}/test` | Isaac Lab Franka cube-stack table | Isaac Lab's 10 human stacking demos (new motion) | 10 × 842 |

Use only the version that matches the checkpoint's training data:
```bash
python -m src.eval.run --opt src/config/rgbd_kinfilm.yml \
    --ckpt_path results/rgbd_kinfilm_v2_in5/models/net_g_latest.pth \
    --datasets data/isaac_kitchen_with_orange_v2/test data/isaac_lightwheel_toyroom_v2/test data/isaaclab_stack_v2/test \
    --output_dir results/rgbd_kinfilm_v2_in5/eval_isaac
python -m src.eval.run --compute_baseline_metrics \
    --datasets data/isaac_kitchen_with_orange_v2/test data/isaac_lightwheel_toyroom_v2/test data/isaaclab_stack_v2/test \
    --output_dir results/blur_input/eval_isaac                                              # blurred input as a reference
```
- Same `--datasets` folders as for LIBERO; LIBERO and Isaac sets can be mixed in one run. Outputs are labelled by the dataset name, e.g. `per_frame_isaac_kitchen_with_orange_v2.csv`.
- To regenerate the data (env `isaac`: `pip install "isaacsim[all,extscache]==5.1.0" --extra-index-url https://pypi.nvidia.com`, Python 3.11), see the docstrings of `datagen/gen_isaac_blur.py` (LeIsaac scenes, in `data/isaac_scenes/`) and `datagen/gen_isaac_stack_blur.py` (demos in `data/isaaclab_stack/dataset.hdf5`).

### Experiment grid (per research question)
Train, then evaluate, every combination.

| RQ | question | vary |
|---|---|---|
| RQ1 | do depth / kinematics help? | variant x `dataset` (v2, v1) |
| RQ2 | does temporal context change the benefit? | variant x `in_seq_length` / `out_seq_length` (1/1 with `model_stride=0`, 3/1, 7/5; 5/3 is RQ1) |
| RQ3 | where does each input help? | per-frame analysis of the RQ1 `per_frame_*.csv` (rotation fraction, depth, blur size) |
| RQ4 | robustness to corrupted inputs | the perturbations above, on the RQ1 v2 models |
| (opt.) | blurred depth | `rgbd`, `rgbd_kinfilm` with `--set variant=<v>_depthblur datasets.train.dataroots.depth=data/libero_blur_v2/train/depth_blur datasets.val.dataroots.depth=data/libero_blur_v2/test/depth_blur` |

`out_seq_length` is always `in_seq_length - 2`, except 1/1 (single-frame deblurring: also `model_stride=0`).

### Visuals
```bash
python -m src.eval.visualize results/rgb_v2_in5_seed13/eval/frames_libero_blur_v2 results/rgbd_kinfilm_v2_in5_seed13/eval/frames_libero_blur_v2 \
    --n_clips 4 --video                     # -> outputs/vis/: strips + error maps + mp4s (needs --save_frames)
```

## Layout

| path | what |
|---|---|
| `src/` | training / testing entry points, configs, dataloader, models, `eval/` (`run.py` = restore + metrics, `visualize.py`) |
| `datagen/` | LIBERO blur dataset generator; `gen_isaac_blur.py` / `gen_isaac_stack_blur.py` for the Isaac Sim unseen-scene test sets |
| `third_party/` | DAVIDE-Benchmark, LIBERO (not tracked) |
| `results/`, `outputs/` | checkpoints, restored frames, metrics (not tracked) |
