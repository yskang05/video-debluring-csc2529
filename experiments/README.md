# Experiments (snapshot 2026-11-22)

All numbers are **masked PSNR on the v2 test set**: only rows 0–175 are scored, since the always-sharp gripper below them is excluded. 25k iterations, batch 2, last checkpoint, evaluated with torch 2.5.1.

The figures and summary CSVs are tracked here. The raw per-frame CSVs, checkpoints and frames are in `outputs/` and `results/`, which are gitignored. The scripts read from `outputs/...`.

| Folder | Contents |
|---|---|
| `figures/rq2_input_length.png` | RQ2: 3/5/7 input frames × 4 variants × 3 seeds, 192 crop |
| `figures/rq3_motion_severity_depth.png` | RQ3: v1 vs v2 test, gain vs blur size, gain vs scene depth |
| `figures/c256_dblur.png` | 256 vs 192 training crop; sharp vs blurred depth (in5, 3 seeds) |
| `figures/rq4_robustness.png` | RQ4: test-time noise / scale / sync on kinematics, noise / holes / blur on depth |
| `qualitative/` | Strips and mp4s: blurred / RGB / RGB+K / RGB+D / RGB+D+K / GT, with error maps |
| `tables/` | Per-run means and mean ± std CSVs, plus `CSC2529-Final_filled.xlsx` (the team sheet with every result filled in) |
| `scripts/` | Plot scripts and `run_all.sh` (robustness evals on the local 3090, conda env `davide_owen`) |
| `cluster/killarney/` | Slurm job scripts. Workdir: `/scratch/owensun/deblur_2026-11-17` |

## Headline numbers (in5, mean of 3 seeds)

| Training crop | RGB | RGB+K | RGB+D | RGB+D+K |
|---|---|---|---|---|
| 192 | 31.66 | 32.27 | 32.77 | 33.07 |
| 256 | 31.74 | 32.28 | 32.87 | 33.16 |
| 256, blurred depth (train and test) | – | – | 31.86 | 32.49 |

The blurred input scores 28.61.

- **RQ2:** gain over RGB is constant across 3, 5 and 7 frames.
- **RQ3:** depth helps more under rotation and large blur, and less for far scenes.
- **RQ4:** models trained on clean inputs are fragile. 5% depth noise pushes RGB+D below the blurred input.
