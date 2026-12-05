# Kinematics and Depth Conditioned Video Deblurring for Robot Cameras

CSC2529 (Computational Imaging, University of Toronto, Fall 2026) final project by **Shengxiang (Owen) Sun** and **Yoonsu Kang**.

Does conditioning a video deblurring network on the information a robot already has, **depth** (RGB-D sensor) and the
**6-DoF camera motion during each exposure** (forward kinematics), improve deblurring of wrist-camera video compared
with RGB alone, RGB + depth, or RGB + kinematics?

- Report: [`report/main.pdf`](report/main.pdf) (sources in `report/`)
- Poster: [`experiments/poster/CSC2529-FinalPoster_v3_preview.pdf`](experiments/poster/CSC2529-FinalPoster_v3_preview.pdf)
- Proposal: [`docs/CSC2529_Shengxiang_Yoonsu_Project_Proposal_final.pdf`](docs/CSC2529_Shengxiang_Yoonsu_Project_Proposal_final.pdf)

**Headline result** (LIBERO v2 test set, unseen scenes, 5 input frames, mean of 3 seeds, PSNR above the gripper):

| Inputs | PSNR (dB) | SSIM | LPIPS |
|---|---|---|---|
| Blurry input | 28.61 | 0.892 | 0.155 |
| RGB (Shift-Net+) | 31.66 | 0.924 | 0.092 |
| RGB-K (+ kinematics, ours) | 32.27 | 0.930 | 0.081 |
| RGB-D (+ depth, = DAVIDE) | 32.77 | 0.935 | 0.080 |
| **RGB-K-D (+ both, ours)** | **33.07** | **0.939** | **0.071** |

## Contents

| Path | What |
|---|---|
| `datagen/` | Blur dataset generators: LIBERO/MuJoCo (`gen_libero_blur.py`, `run_all.py`), Isaac Sim unseen-scene test sets (`gen_isaac_blur.py`, `gen_isaac_stack_blur.py`). See `datagen/README.md` for the data layout. |
| `src/models/arch.py` | `KinematicsShiftNetPlus`: DAVIDE's Shift-Net+ with the kinematics MLP + FiLM branch (our method) |
| `src/models/model.py` | BasicSR model wrapper (feeds depth / kinematics, registers LPIPS) |
| `src/dataloader.py` | LIBERO dataset: DAVIDE loading + per-frame exposure kinematics + test-time sensor perturbations (RQ4) |
| `src/config/*.yml` | One self-contained config per variant: `rgb`, `rgb_kinfilm` (RGB-K), `rgbd` (RGB-D), `rgbd_kinfilm` (RGB-K-D) |
| `src/train.py`, `src/options.py` | Training entry point (`--set key=value` overrides, auto-resume, wandb) |
| `src/eval/run.py` | Restore full test clips and compute masked/unmasked PSNR, SSIM, LPIPS per frame |
| `src/eval/visualize.py` | Comparison strips with error maps and side-by-side videos |
| `experiments/` | Everything behind the report: result tables, analysis/plot scripts, cluster job scripts, figures, poster (see `experiments/README.md`) |
| `report/` | LaTeX source of the report (CVPR 2026 template) and its figures |
| `envs/` | Pinned requirements of the two Python environments |
| `third_party/` | DAVIDE-Benchmark (BasicSR fork) and LIBERO, cloned during setup (not tracked) |

## 1. Installation

Linux with an NVIDIA GPU (we used RTX 3090 and L40S). DAVIDE's shift/attention CUDA ops are JIT-compiled on first
import, so a CUDA toolkit (`nvcc`) matching PyTorch is needed.

```bash
git clone https://github.com/yskang05/video-debluring-csc2529.git && cd video-debluring-csc2529
git clone https://github.com/germanftv/DAVIDE-Benckmark.git third_party/DAVIDE-Benchmark
git -C third_party/DAVIDE-Benchmark checkout de33946
```

**Option A, the environment of all reported numbers** (Python 3.11, PyTorch 2.5.1 + CUDA 12.4):
```bash
conda create -n deblur-eval python=3.11 -y && conda activate deblur-eval
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
pip install -r envs/requirements-torch25.txt
pip install -e third_party/DAVIDE-Benchmark --no-deps          # basicsr
export CUDA_HOME=/usr/local/cuda-12.6 TORCH_CUDA_ARCH_LIST=8.6  # your CUDA 12.x toolkit and GPU arch (8.9 for L40S)
export PYTHONPATH=$PWD:$PWD/third_party/DAVIDE-Benchmark
```

**Option B, DAVIDE's original environment** (Python 3.9, PyTorch 1.13.1 + CUDA 11.7):
```bash
cd third_party/DAVIDE-Benchmark && conda env create -n davide -f env.yml && conda activate davide
pip install -e . && pip install lpips wandb omegaconf pandas && cd ../..
conda install -c nvidia/label/cuda-11.7.1 cuda-nvcc=11.7 -y
conda install -c conda-forge gcc_linux-64=11.4 gxx_linux-64=11.4 -y   # nvcc 11.7 rejects gcc >= 12
B=$CONDA_PREFIX/bin; export CC=$B/x86_64-conda-linux-gnu-gcc CXX=$B/x86_64-conda-linux-gnu-g++ CUDAHOSTCXX=$CXX
```
Both environments train and evaluate the same code. They differ numerically: evaluating the same checkpoint with
torch 1.13 gives 0.07-0.17 dB lower PSNR for the depth models than with torch 2.5.1. All numbers in the report use
torch 2.5.1.

Sanity check (builds the CUDA ops, times forward/backward passes): `python test.py --crop 128 --batch 1 --iters 3`.
LPIPS downloads AlexNet weights on first use; on offline compute nodes copy `~/.cache/torch/hub/checkpoints/` over.

## 2. Data

`data/` is not tracked. Each dataset folder follows DAVIDE's layout:
```
data/libero_blur_v2/{train,test}/{gt,blur,depth,depth_blur}/<clip>/00000000.png   # 256x256; depth = uint16 mm
data/libero_blur_v2/{train,test}/kinematics/<clip>.npz                          # exposure-time camera poses etc.
data/libero_blur_v2/meta_info_{train,test}.txt
```

**Generate the LIBERO blur dataset** (separate env, `envs/requirements-datagen.txt`; ~26 GB per version). v1 has no camera-mount shake; v2 (used for all models) adds a 0-5 deg, 2-12 Hz mount shake to the same clips:
```bash
conda activate deblur
export LIBERO_CONFIG_PATH=$PWD/.libero_cfg MUJOCO_GL=egl
python datagen/download_slim.py data/libero_slim libero_spatial libero_object libero_goal libero_10 libero_90
python datagen/run_all.py --src data/libero_slim --out data/libero_blur_v1 --workers 16
python datagen/run_all.py --src data/libero_slim --out data/libero_blur_v2 --workers 16 --extra "--shake_deg 0 5"
python datagen/viz_check.py --root data/libero_blur_v2/test --out outputs/datagen_check   # visual check
```
Train/test splits are scene-disjoint (test scenes: KITCHEN_SCENE3/7, LIVING_ROOM_SCENE4, STUDY_SCENE3); 2,240 training
and 180 test clips.

**Isaac Sim unseen-scene test sets** (Isaac Sim 5.1, Python 3.11:
`pip install "isaacsim[all,extscache]==5.1.0" --extra-index-url https://pypi.nvidia.com`):
```bash
conda activate isaac
OMNI_KIT_ACCEPT_EULA=YES python datagen/gen_isaac_blur.py --version v2 --n_clips 20   # Kitchen + Toyroom (LeIsaac scenes)
OMNI_KIT_ACCEPT_EULA=YES python datagen/gen_isaac_stack_blur.py --version v2          # Isaac Lab cube stacking
```
| folder | scene | motion | clips x frames |
|---|---|---|---|
| `data/isaac_kitchen_with_orange_v2/test` | LeIsaac *Kitchen with Orange* | 20 LIBERO test trajectories | 20, 1144 |
| `data/isaac_lightwheel_toyroom_v2/test` | LeIsaac *Lightwheel Toyroom* | the same 20 trajectories | 20, 1144 |
| `data/isaaclab_stack_v2/test` | Isaac Lab Franka cube stack | 10 human stacking demos (new motion) | 10, 842 |

The scene assets go in `data/isaac_scenes/` and the Isaac Lab demos in `data/isaaclab_stack/dataset.hdf5`; see the
docstrings of the two scripts.

## 3. Pretrained checkpoints

The seed-13 models used for the qualitative figures are on Hugging Face ([theOman/CSC2529_Project](https://huggingface.co/theOman/CSC2529_Project)) and in the submission archive:
```bash
hf download theOman/CSC2529_Project --local-dir checkpoints   # pip install huggingface_hub
```

| `checkpoints/<run>/net_g_latest.pth` | config | training |
|---|---|---|
| `rgb_v2_in5_seed13` | `src/config/rgb.yml` | 192 crops |
| `rgb_kinfilm_v2_in5_seed13` | `src/config/rgb_kinfilm.yml` | 192 crops |
| `rgbd_v2_in5_seed13` | `src/config/rgbd.yml` | 192 crops |
| `rgbd_kinfilm_v2_in5_seed13` | `src/config/rgbd_kinfilm.yml` | 192 crops |
| `rgbd_kinfilm_v2_in5_seed13_c256` | `src/config/rgbd_kinfilm.yml` | full 256 frames |
| `rgbd_kinfilm_v2_in5_seed13_c256_dblur` | `src/config/rgbd_kinfilm.yml` | full frames, blurred depth (evaluate with `--depth_dir depth_blur`) |

## 4. Quick start: evaluate a checkpoint

From the repo root:
```bash
python -m src.eval.run --opt src/config/rgbd_kinfilm.yml \
    --ckpt_path checkpoints/rgbd_kinfilm_v2_in5_seed13/net_g_latest.pth \
    --datasets data/libero_blur_v2/test --output_dir results/rgbd_kinfilm_v2_in5_seed13/eval --save_frames
python -m src.eval.run --compute_baseline_metrics --datasets data/libero_blur_v2/test \
    --output_dir results/blur_input/eval                                                   # blurry input as a reference
```
- Writes `results.txt` (mean PSNR / SSIM / LPIPS per dataset), `per_frame_<dataset>.csv` (also blur size, rotation share
  and scene depth of every frame) and, with `--save_frames`, the restored PNGs in `frames_<dataset>/`.
- `psnr_masked` etc. are computed on rows 0-175, above the always-sharp gripper; this is the metric in the report.
- `--datasets` takes any folders with `gt/ blur/ depth/ kinematics/` (LIBERO and Isaac sets can be mixed).
- `--depth_dir depth_blur` feeds the exposure-averaged depth (for the blurred-depth models and the RQ4 test).
- Pass the same `--set` overrides as in training, e.g. `--set in_seq_length=7 out_seq_length=5` for 7-frame models.

Comparison strips and videos (needs `--save_frames` outputs):
```bash
python -m src.eval.visualize results/rgb_v2_in5_seed13/eval/frames_libero_blur_v2 \
    results/rgbd_kinfilm_v2_in5_seed13/eval/frames_libero_blur_v2 --n_clips 4 --video   # -> outputs/vis/
```

## 5. Training

```bash
python -m src.train --opt src/config/rgbd_kinfilm.yml                    # -> results/rgbd_kinfilm_v2_in5_seed13/
python -m src.train --opt src/config/rgb.yml --set manual_seed=10 in_seq_length=7 out_seq_length=5
python -m src.train --opt src/config/rgbd_kinfilm.yml --name rgbd_kinfilm_v2_in5_seed13_c256_dblur --set \
    datasets.train.cropping.gt_patch_size=256 \
    datasets.train.dataroots.depth=data/libero_blur_v2/train/depth_blur datasets.val.dataroots.depth=data/libero_blur_v2/test/depth_blur
```
- Defaults: v2, seed 13, 5 frames in / 3 out, random 192x192 crops, batch 2, 25k iterations, L1, AdamW 3e-4 with
  cosine decay. About 2-4 h on one L40S or RTX 3090.
- `--set key=value` overrides any (nested) config key; `--name` sets the run folder. `out_seq_length` is always
  `in_seq_length - 2`.
- Re-running the same command resumes an interrupted run. Each launch saves its resolved config in `results/<name>/`.
- We always report the last checkpoint (`net_g_latest.pth`).
- `--use_wandb` logs to Weights & Biases (`wandb login` once).

## 6. Reproducing the report

The full grid (58 models) was trained on the Killarney cluster with `experiments/cluster/killarney/` (Slurm; edit the
paths and account). Per research question:

| Report item | How it was produced |
|---|---|
| Tab. 1, Fig. 5 (RQ1, RQ2): 4 variants x {3,5,7} frames x 3 seeds | `train_job.sh` for `VARIANT x IN x SEED` (it trains, then runs `src.eval.run`); summaries in `experiments/tables/c192_sweep_{run_means,summary}.csv` |
| Tab. 2: full-frame training, blurred depth | `submit_c256.sh` (adds `_c256` and `_c256_dblur` runs); `experiments/tables/c256_dblur_run_means.csv` |
| Fig. 6 (RQ3): gains by blur size / rotation / depth, v1 vs v2 | per-frame CSVs of the in5 runs, packed in `experiments/tables/rq3_*.csv.gz` |
| Fig. 7 and Tab. 2 last row (RQ4): sensor corruptions | `experiments/scripts/run_all.sh` (test-time `--set datasets.val.perturb...` and `--depth_dir depth_blur`); `experiments/tables/robustness_summary.csv` |
| Tab. 3, Fig. 8 (RQ5): unseen Isaac scenes | `experiments/scripts/run_isaac.sh`; `experiments/tables/isaac_summary.csv` |
| Fig. 1, 4, 8: qualitative | restored frames from `--save_frames` (seed 13); `experiments/figures/cherry_pick*` |
| Fig. 2, 3: diagrams | cut from the poster with `experiments/scripts/crop_poster_diagrams.py` |

All report figures are regenerated from these tables (and, for the image figures, from the data and restored frames) with
```bash
python experiments/scripts/paper_figures.py          # -> report/figures/*.pdf (prints the statistics quoted in the text)
cd report && tectonic -X compile main.tex            # or: latexmk -pdf main.tex
```

**RQ4 perturbations** (test-time keys under `datasets.val.perturb.`, implemented in `src/dataloader.py`):

| key | levels | meaning |
|---|---|---|
| `kinematics.noise_std` | 0.5, 1, 2 | Gaussian noise on every sub-pose (cm / deg) |
| `kinematics.scale` | 0, 0.5, 1.5 | multiply the motion (0 = zeroed) |
| `kinematics.sync_shift` | 1, 2, 4 | use the kinematics of frame t + shift |
| `depth.noise_std` | 0.05, 0.1, 0.2 | multiplicative Gaussian depth noise |
| `depth.hole_frac` | 0.1, 0.3, 0.5 | fraction of depth replaced by blocky holes |

## Acknowledgements

The backbone, depth fusion and training framework come from
[DAVIDE](https://github.com/germanftv/DAVIDE-Benckmark) (Torres et al., ECCV 2024), built on
[Shift-Net](https://github.com/dasongli1/Shift-Net) and [BasicSR](https://github.com/XPixelGroup/BasicSR).
The data generator replays [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) demonstrations in
[robosuite](https://robosuite.ai)/MuJoCo; the unseen-scene sets use Isaac Sim, LeIsaac scenes and Isaac Lab.
Training ran on the Killarney cluster of the Digital Research Alliance of Canada.
