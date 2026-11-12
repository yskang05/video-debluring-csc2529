# LIBERO motion-blur dataset

```bash
conda activate deblur
export LIBERO_CONFIG_PATH=$PWD/.libero_cfg MUJOCO_GL=egl
python datagen/download_slim.py data/libero_slim libero_spatial libero_object libero_goal libero_10 libero_90
python datagen/run_all.py --src data/libero_slim --out data/libero_blur_v1 --workers 16
python datagen/viz_check.py --root data/libero_blur_v1/test --out outputs/datagen_check
```

## Layout (DAVIDE-Benchmark compatible)
```
<out>/{train,test}/gt/<clip>/00000000.png     sharp RGB at mid-exposure
<out>/{train,test}/blur/<clip>/00000000.png   blurred RGB (linear-space average of 500 Hz renders)
<out>/{train,test}/depth/<clip>/00000000.png  uint16 depth in mm at mid-exposure (DAVIDE reads /1000)
<out>/{train,test}/depth_blur/<clip>/00000000.png  uint16 depth in mm averaged over the exposure (ablation input)
<out>/{train,test}/kinematics/<clip>.npz
<out>/meta_info_{train,test}.txt              "clip n (H,W,3) 00000000 1"
```

## kinematics npz
| key | shape | meaning |
|---|---|---|
| K | 3x3 | intrinsics |
| mid_pose | T x4x4 | camera->world at mid-exposure (OpenCV axes) |
| exp_poses | T x9x4x4 | camera->world at 9 evenly spaced times in the exposure |
| exp_times | 9 | seconds relative to mid-exposure |
| rel_twist | T x9x6 | sub-pose relative to mid camera: [t, rotvec] |
| cam_vel | T x6 | [v m/s, w rad/s] in camera frame at mid-exposure |
| qpos, qvel | T x7 | Panda joint state (what a real robot's encoders give) |
| blur_px, blur_px_rot, blur_px_trans | T | mean blur path length (px): full / rotation-only / translation-only |
| exposure_s, frame_dt_s, speedup, duty | scalar | timing |

Test split = scene-disjoint (KITCHEN_SCENE3/7, LIVING_ROOM_SCENE4, STUDY_SCENE3).
