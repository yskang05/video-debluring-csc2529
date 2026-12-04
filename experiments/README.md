# Experiments

Everything behind the report and the poster. All metrics are on the LIBERO v2 test set (unseen scenes) unless noted,
computed above the always-sharp gripper (rows 0-175), with the last checkpoint after 25k iterations, mean over seeds
10/13/17, evaluated with torch 2.5.1. The blurry input scores 28.61 dB PSNR / 0.892 SSIM / 0.155 LPIPS.

Raw outputs (checkpoints, restored frames, per-frame CSVs; ~95 GB) live in the untracked `outputs/` and `results/`
folders. The summaries below are what the report uses.

## Tables (`tables/`)

| File | Contents | Report |
|---|---|---|
| `c192_sweep_run_means.csv`, `c192_sweep_summary.csv` | 4 variants x {3,5,7} input frames x 3 seeds, 192 crops: per-run means and mean/std | Tab. 1, Fig. 5 |
| `c256_dblur_run_means.csv` | in5 runs: 192 crops vs full 256 frames vs blurred depth (train + test) | Tab. 2 |
| `rq3_per_frame_in5.csv.gz` | per-frame PSNR of the 12 in5 runs with each frame's blur size, rotation share and scene depth | Fig. 6 (b-d) |
| `rq3_v1_v2_seed13.csv.gz` | per-frame PSNR of the seed-13 in5 models on the v1 and v2 test sets | Fig. 6 (a) |
| `robustness_summary.csv` | seed-13 in5 models under test-time kinematics / depth corruptions | Fig. 7, Tab. 2 |
| `isaac_summary.csv` | three unseen Isaac Sim scenes, 5 models x 3 seeds | Tab. 3 |
| `CSC2529-Final_filled.xlsx` | the team's results sheet with every number filled in | - |

## Scripts (`scripts/`)

| Script | What |
|---|---|
| `paper_figures.py` | All report figures (`report/figures/*.pdf`) from the tables above (+ data / restored frames for the image grids); prints the statistics quoted in the text |
| `crop_poster_diagrams.py` | Cuts the architecture and data-generation diagrams out of the poster PDF (vector) |
| `run_all.sh` | RQ4: test-time corruptions of the seed-13 in5 models (local GPU) |
| `run_isaac.sh` | RQ5: Isaac Sim evaluation of the in5 models (192 and 256 crops, blurred depth), seeds 13/10/17 |
| `env_local.sh` | conda env and CUDA paths used by the two scripts above (edit for your machine) |
| `plot_sweep.py`, `plot_rq3.py`, `plot_c256_dblur.py`, `plot_robustness.py`, `plot_isaac.py` | the earlier exploratory figures in `figures/` (read the raw `outputs/` folders) |
| `vis_showcase.py` | Isaac comparison strips/videos (wraps `src.eval.visualize` with a high-blur frame picker) |
| `plot_poster_charts.py`, `relayout_poster_v3.py` | poster charts and layout |
| `fill_sheet_*.py` | filled `tables/CSC2529-Final_filled.xlsx` from the result CSVs |

## Cluster jobs (`cluster/killarney/`)

Slurm scripts for the 58 training runs on the Killarney cluster (L40S). `common.sh` copies the dataset tarballs to node-local
storage, `env.sh` loads the modules and the venv (Python 3.11, torch 2.5.1, `envs/requirements-torch25.txt`).
`train_job.sh` trains one `(VARIANT, IN, SEED)` and evaluates it with `src.eval.run`; `submit_c256.sh` submits the
full-frame and blurred-depth runs. Run names: `<variant>_v2_in<N>_seed<S>[_c256][_c256_dblur]`.

## Figures, poster and qualitative results

- `figures/cherry_pick*/`: hand-picked LIBERO and Isaac frames (inputs, outputs of every variant, depth, PSNR in
  `info.txt`) used for the qualitative figures; `figures/*.png`: exploratory plots.
- `qualitative/`: comparison strips with error maps and side-by-side videos (blurry / RGB / RGB-K / RGB-D / RGB-K-D / GT).
- `poster/`: poster PDF and its charts; `poster_script.txt`: the 3-4 minute poster presentation script.
- `report/`: the interactive results page used for team meetings.

## Notes

- PyTorch 1.13 (DAVIDE's original environment) gives 0.07-0.17 dB lower PSNR than torch 2.5.1 for the depth models
  when evaluating the same checkpoint; all reported numbers use torch 2.5.1.
- The robustness study (RQ4) uses one independently trained seed-13 model per variant (32.70 dB for RGB-D and 33.03 dB
  for RGB-K-D with clean inputs, within 0.1 dB of the 3-seed means).
- The RQ4 time-offset curve is not monotonic (1 frame hurts more than 2); a likely cause is the periodic camera-mount shake.
