# Does depth + camera motion help video deblurring?

Compares RGB-only, +depth, +kinematics and +both variants of DAVIDE (ShiftNet+) on a blurred LIBERO dataset.
Research questions: see `docs/CSC2529_Shengxiang_Yoonsu_Project_Proposal_final.pdf`. Running experiments: [RUN.md](RUN.md).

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

```bash
python -m src.train --opt src/config/rgb.yml --use_wandb
python -m src.test  --opt src/config/rgb.yml --ckpt_path results/rgb_v2_in5_seed13/models/net_g_latest.pth
python -m src.eval.metrics "results/*/*" blur:v1 blur:v2
```

Variants: `rgb`, `rgbd`, `rgb_kinfilm`, `rgbd_kinfilm` (`src/config/<variant>.yml`). Overrides, resuming, the per-RQ experiment grid, robustness tests and timings are all in [RUN.md](RUN.md).

## Layout

| path | what |
|---|---|
| `src/` | training / testing entry points, configs, dataloader, models, `eval/` (metrics, visuals) |
| `datagen/` | LIBERO blur dataset generator |
| `third_party/` | DAVIDE-Benchmark, LIBERO (not tracked) |
| `results/`, `outputs/` | checkpoints, restored frames, metrics, plots (not tracked) |
