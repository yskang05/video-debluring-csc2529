# Kinematics and Depth Conditioned Video Deblurring for Robot Cameras

CSC2529 (Computational Imaging, University of Toronto, Fall 2026) final project by **Shengxiang (Owen) Sun** and **Yoonsu Kang**.

Does conditioning a video deblurring network on the information a robot already has, **depth** (RGB-D sensor) and the
**6-DoF camera motion during each exposure** (forward kinematics), improve deblurring of wrist-camera video compared
with RGB alone, RGB + depth, or RGB + kinematics?

## Contents

```
datagen/   motion-blur dataset generation: LIBERO/MuJoCo (Section 1) and Isaac Sim unseen scenes (Section 6)
src/       model, dataloader, training and evaluation code; configs in src/config/
envs/      pinned Python requirements
test.py    sanity check for DAVIDE's CUDA ops
```
`third_party/` (DAVIDE-Benchmark and LIBERO) and `data/` are not included; they are created during setup (below).

Two environments are needed: one for **data generation** (Python 3.10, MuJoCo, LIBERO) and one for
**training / evaluation** (PyTorch + DAVIDE); a third, optional one (Isaac Sim) renders the unseen-scene test sets. If you only want to evaluate the pretrained checkpoints you still need the LIBERO test
set, so start with Section 1.

## 1. Data generation (LIBERO)

### 1.1 Environment and LIBERO

Linux, Python 3.10. Rendering is headless MuJoCo (EGL), so a GPU with EGL drivers is recommended.

```bash
conda create -n deblur python=3.10 -y && conda activate deblur
git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git third_party/LIBERO
pip install -r envs/requirements-datagen.txt          # robosuite 1.4.0, MuJoCo 3.3.4 + what LIBERO imports (not LIBERO's requirements.txt)
# make `import libero` resolve to the clone without installing it
echo "$PWD/third_party/LIBERO" > $(python -c 'import site; print(site.getsitepackages()[0])')/libero_local.pth

export LIBERO_CONFIG_PATH=$PWD/.libero_cfg MUJOCO_GL=egl
python -c "import libero.libero"   # one-time: LIBERO asks whether to set a custom dataset path; answer N
```

The generator only uses LIBERO's BDDL task files and scene assets from the clone. The demonstrations themselves are
downloaded in the next step, so you do not need to follow LIBERO's own dataset download instructions.

### 1.2 Download the LIBERO demonstrations

`download_slim.py` fetches the LIBERO hdf5 files from the Hugging Face dataset
[`yifengzhu-hf/LIBERO-datasets`](https://huggingface.co/datasets/yifengzhu-hf/LIBERO-datasets) one at a time, keeps
only the simulator states, actions and attributes (the recorded images are not needed), and deletes the raw file.
Requires `wget`.

```bash
python datagen/download_slim.py data/libero_slim libero_spatial libero_object libero_goal libero_10 libero_90
```

### 1.3 Generate the blur datasets

Each demonstration is replayed in MuJoCo at the 500 Hz physics rate, sped up by a random factor (1-4x per clip), and
every exposure window is rendered at every physics step. The blurred frame is the linear-space mean of those renders,
the sharp ground truth is the render at mid-exposure. Depth and the exact camera poses during each exposure are stored
alongside. ~26 GB per version.

```bash
python datagen/run_all.py --src data/libero_slim --out data/libero_blur_v1 --workers 16
python datagen/run_all.py --src data/libero_slim --out data/libero_blur_v2 --workers 16 --extra "--shake_deg 0 5"
python datagen/viz_check.py --root data/libero_blur_v2/test --out outputs/datagen_check   # visual check
```

- **v1** has translation-dominated blur. **v2** (used for all models) uses the same clips and seeds and adds a random
  0-5 deg, 2-12 Hz camera-mount shake, so ~40% of frames are rotation-dominated.
- Train/test splits are scene-disjoint (test scenes: KITCHEN_SCENE3/7, LIVING_ROOM_SCENE4, STUDY_SCENE3): 2,240
  training and 180 test clips (`--train_demos 20 --test_demos 10` per task by default).
- `--extra` passes options to `gen_libero_blur.py` (`--speedup`, `--duty`, `--fps`, `--shake_deg`, `--shake_hz`,
  `--seed`, ...); see `python datagen/gen_libero_blur.py --help`.

### 1.4 Dataset layout (DAVIDE-Benchmark compatible)

```
<out>/{train,test}/gt/<clip>/00000000.png          sharp RGB at mid-exposure (256x256)
<out>/{train,test}/blur/<clip>/00000000.png        blurred RGB (linear-space average of 500 Hz renders)
<out>/{train,test}/depth/<clip>/00000000.png       uint16 depth in mm at mid-exposure (DAVIDE reads /1000)
<out>/{train,test}/depth_blur/<clip>/00000000.png  uint16 depth in mm averaged over the exposure (ablation input)
<out>/{train,test}/kinematics/<clip>.npz
<out>/meta_info_{train,test}.txt                   "clip n (H,W,3) 00000000 1"
```

Contents of `kinematics/<clip>.npz` (T = number of frames):

| key | shape | meaning |
|---|---|---|
| `K` | 3x3 | intrinsics |
| `mid_pose` | T x 4x4 | camera->world at mid-exposure (OpenCV axes) |
| `exp_poses` | T x 9x4x4 | camera->world at 9 evenly spaced times in the exposure |
| `exp_times` | 9 | seconds relative to mid-exposure |
| `rel_twist` | T x 9x6 | sub-pose relative to the mid-exposure camera: `[translation m, rotvec rad]` (the model's kinematics input) |
| `cam_vel` | T x 6 | `[v m/s, w rad/s]` in the camera frame at mid-exposure |
| `qpos`, `qvel` | T x 7 | Panda joint state (what a real robot's encoders give) |
| `blur_px`, `blur_px_rot`, `blur_px_trans` | T | mean blur path length (px): full / rotation-only / translation-only |
| `exposure_s`, `frame_dt_s`, `speedup`, `duty` | scalar | timing |

## 2. Training / evaluation environment

Linux with an NVIDIA GPU (we used RTX 3090 and L40S). DAVIDE's shift/attention CUDA ops are JIT-compiled on first
import, so a CUDA toolkit (`nvcc`) matching PyTorch is needed. First clone DAVIDE at the commit we used:

```bash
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

## 3. Pretrained checkpoints

The models are on Hugging Face: [gzgzys9887/Fall2026_CSC2529_final_project](https://huggingface.co/gzgzys9887/Fall2026_CSC2529_final_project).
```bash
pip install huggingface_hub
hf download gzgzys9887/Fall2026_CSC2529_final_project --local-dir checkpoints
```

## 4. Evaluation

From the repo root:
```bash
python -m src.eval.run --opt src/config/rgbd_kinfilm.yml \
    --ckpt_path checkpoints/rgbd_kinfilm_in5_c256_dblur/net_g_latest.pth --depth_dir depth_blur \
    --datasets data/libero_blur_v2/test --output_dir results/rgbd_kinfilm_in5_c256_dblur/eval --save_frames
python -m src.eval.run --compute_baseline_metrics --datasets data/libero_blur_v2/test \
    --output_dir results/blur_input/eval                                                   # blurry input as a reference
```
- Writes `results.txt` (mean PSNR / SSIM / LPIPS per dataset), `per_frame_<dataset>.csv` (also blur size, rotation share
  and scene depth of every frame) and, with `--save_frames`, the restored PNGs in `frames_<dataset>/`.
- `psnr_masked` etc. are computed on rows 0-175, above the always-sharp gripper; this is the metric we report.
- `--datasets` takes any folders with `gt/ blur/ depth/ kinematics/`.
- `--depth_dir depth_blur` feeds the exposure-averaged depth: use it for every `*_dblur` checkpoint (the report's default
  RGB-D / RGB-K-D models); the `rgbd*_c256` checkpoints without `_dblur` use the default sharp `depth`.
- Pass the same `--set` overrides as in training, e.g. `--set in_seq_length=7 out_seq_length=5` for 7-frame models.

Comparison strips and videos (needs `--save_frames` outputs):
```bash
python -m src.eval.visualize results/rgb_in5_c256/eval/frames_libero_blur_v2 \
    results/rgbd_kinfilm_in5_c256_dblur/eval/frames_libero_blur_v2 --n_clips 4 --video   # -> outputs/vis/
```

## 5. Training

```bash
python -m src.train --opt src/config/rgbd_kinfilm.yml                    # -> results/rgbd_kinfilm_v2_in5_seed13/
python -m src.train --opt src/config/rgb.yml --set manual_seed=10 in_seq_length=7 out_seq_length=5
# depth models with blurred depth (the report's default RGB-D / RGB-K-D):
python -m src.train --opt src/config/rgbd_kinfilm.yml --name rgbd_kinfilm_in5_c256_dblur --set \
    datasets.train.dataroots.depth=data/libero_blur_v2/train/depth_blur datasets.val.dataroots.depth=data/libero_blur_v2/test/depth_blur
```
- Defaults: v2, seed 13, 5 frames in / 3 out, full 256x256 frames, batch 2, 25k iterations, L1, AdamW 3e-4 with
  cosine decay.
- `--set key=value` overrides any (nested) config key; `--name` sets the run folder. `out_seq_length` is always
  `in_seq_length - 2`.
- Re-running the same command resumes an interrupted run. Each launch saves its resolved config in `results/<name>/`.
- `--use_wandb` logs to Weights & Biases (`wandb login` once).

## 6. Optional: Isaac Sim unseen-scene test sets

Three extra test sets (report Sec. RQ5) render new scenes, and for cube stacking new motion, with the same blur model
and the same output layout as Section 1.4, so they can be passed straight to `src.eval.run --datasets`.

| folder | scene | motion | script |
|---|---|---|---|
| `data/isaac_kitchen_with_orange_v2/test` | LeIsaac *Kitchen with Orange* | 20 LIBERO test trajectories | `gen_isaac_blur.py` |
| `data/isaac_lightwheel_toyroom_v2/test` | LeIsaac *Lightwheel Toyroom* | the same 20 trajectories | `gen_isaac_blur.py` |
| `data/isaaclab_stack_v2/test` | Isaac Lab Franka cube stacking | 10 human teleop demos | `gen_isaac_stack_blur.py` |

**Requirements.** A third environment with Isaac Sim 5.1 (Linux with glibc >= 2.35, e.g. Ubuntu 22.04; an NVIDIA RTX
GPU; ~20 GB disk) and internet access: the Franka robot and the cube-stacking scene are streamed from NVIDIA's asset
server. `gen_isaac_blur.py` replays the LIBERO *test* trajectories, so first build `data/libero_slim`,
`data/libero_blur_v1/test` and `data/libero_blur_v2/test` (Sections 1.2-1.3).

```bash
conda create -n isaac python=3.11 -y && conda activate isaac
pip install "isaacsim[all,extscache]==5.1.0" --extra-index-url https://pypi.nvidia.com
pip install h5py          # numpy, scipy and OpenCV come with Isaac Sim; do not install huggingface_hub here (it breaks Isaac's click pin)
```

**Assets.** The two LeIsaac scenes (Lightwheel) are on Hugging Face. Download them with the `hf` CLI from
the `deblur-eval` environment (Section 3). The Isaac Lab demos come from NVIDIA's asset server:
```bash
conda activate deblur-eval
for s in kitchen_with_orange lightwheel_toyroom; do
  hf download LightwheelAI/leisaac_env --include "assets/scenes/$s/*" --local-dir data/leisaac_env
done
mkdir -p data/isaac_scenes && for s in kitchen_with_orange lightwheel_toyroom; do
  ln -sfn ../leisaac_env/assets/scenes/$s data/isaac_scenes/$s      # -> data/isaac_scenes/<scene>/scene.usd
done
mkdir -p data/isaaclab_stack && wget -O data/isaaclab_stack/dataset.hdf5 \
  https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/5.1/Isaac/IsaacLab/Mimic/franka_stack_datasets/dataset.hdf5
```

**Generate** (from the repo root, in the `isaac` environment):
```bash
conda activate isaac
export OMNI_KIT_ACCEPT_EULA=YES
python datagen/gen_isaac_blur.py --scene kitchen_with_orange --version v2 --n_clips 20
python datagen/gen_isaac_blur.py --scene lightwheel_toyroom --version v2 --n_clips 20
python datagen/gen_isaac_stack_blur.py --version v2
```
- The first launch builds Isaac Sim's extension and shader caches (~10 min). If it crashes during this first launch,
  re-run it. Later launches start in ~20 s.
- Isaac Sim swallows stdout: progress goes to `<out>/progress.log` and `<out>/meta_info_test.txt` is rewritten after
  every clip. `--version v1` gives the shake-free variant; `--out` changes the output folder.
- Quick test: `--n_clips 1 --max_frames 4 --max_sub 4` (`gen_isaac_blur.py`) or
  `--demos demo_0 --max_steps 40 --max_sub 4` (`gen_isaac_stack_blur.py`; clips shorter than 3 frames are skipped).

**Evaluate** like any other set, e.g.
```bash
python -m src.eval.run --opt src/config/rgbd_kinfilm.yml \
    --ckpt_path checkpoints/rgbd_kinfilm_in5_c256_dblur/net_g_latest.pth --depth_dir depth_blur \
    --datasets data/isaac_kitchen_with_orange_v2/test data/isaac_lightwheel_toyroom_v2/test data/isaaclab_stack_v2/test \
    --output_dir results/rgbd_kinfilm_in5_c256_dblur/eval_isaac
```

## License and acknowledgements

Our code is released under the MIT license (`LICENSE`). The backbone, depth fusion and training framework come from
[DAVIDE](https://github.com/germanftv/DAVIDE-Benckmark) (Torres et al., ECCV 2024, MIT), built on
[Shift-Net](https://github.com/dasongli1/Shift-Net) and [BasicSR](https://github.com/XPixelGroup/BasicSR).
The data generator replays [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) demonstrations in
[robosuite](https://robosuite.ai)/MuJoCo; the unseen-scene sets use Isaac Sim, LeIsaac scenes and Isaac Lab. Training ran on the Killarney cluster of the Digital Research Alliance of Canada.
