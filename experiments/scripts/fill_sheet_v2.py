"""Add the 2026-11-22 results to CSC2529-Final_filled.xlsx.

The new results are the 256-crop and blurred-depth runs (in5, 3 seeds) and the test-time robustness evals.
Edits Sheet1 in place, below the existing sweep block, and adds two sheets: 'c256_per_seed' and 'robustness'.
Run from the repo root.
"""
import glob
import re

import openpyxl
import pandas as pd
from openpyxl.styles import Font

M: list[str] = ["psnr", "lpips", "ssim", "psnr_masked", "lpips_masked", "ssim_masked"]
LAB: dict[str, str] = {"rgb": "RGB", "rgbd": "RGB-D", "rgb_kinfilm": "RGB-K", "rgbd_kinfilm": "RGB-K-D"}
SHEET = "CSC2529-Final_filled.xlsx"

wb = openpyxl.load_workbook(SHEET)
ws = wb["Sheet1"]
bold = Font(bold=True)

# --- fix the numerics note (the gap comes from the torch 1.13 vs 2.5.1 env, not the GPU) ---
for r in range(1, 60):
    v = ws.cell(r, 1).value
    if isinstance(v, str) and v.startswith("Note: same in5 checkpoints"):
        ws.cell(r, 1, "Note: the same in5 checkpoints evaluated with torch 2.5.1 (killarney L40S and the 3090 env davide_owen agree exactly) "
                      "give masked V2 PSNR RGB 31.63 / RGB-K 32.21 / RGB-D 32.70 / RGB-K-D 33.03. The barbados rows above used the torch 1.13 env: "
                      "depth models are 0.07-0.17 dB lower there, and RGB/RGB-K are identical. All rows below use torch 2.5.1.")
        note_row = r
        break
else:
    raise SystemExit("note row not found")

# --- 256 crop + blurred depth block ---
fs = glob.glob("outputs/sweep_c256/*_v2_in5_seed*_c256*/clean/per_frame.csv")
df = pd.concat([pd.read_csv(f).assign(cfg=re.search(r"seed\d+_(c256\w*)", f).group(1)) for f in fs])
run = df.groupby(["cfg", "variant", "seed"])[M].mean().reset_index()
agg = run.groupby(["cfg", "variant"])[M].mean()

r = note_row + 2
ws.cell(r, 1, "Full-frame training (train crop 256, test 256), in5, mean of 3 seeds (13/10/17), killarney L40S, last ckpt, V2 test only").font = bold
ws.cell(r, 19, "std over seeds: see sheet 'c256_per_seed'"); r += 1
for cfg, dep in [("c256", "x"), ("c256_dblur", "o")]:
    for v in ["rgb", "rgbd", "rgb_kinfilm", "rgbd_kinfilm"]:
        if (cfg, v) not in agg.index:
            continue
        a = agg.loc[(cfg, v)]
        lab = LAB[v] + (f" ({dep})" if "rgbd" in v else "")
        row = [f"{v}_v2_in5_seed13-10-17_{cfg}", lab, "v2", 5] + [None] * 6 + [round(a[m], 4) for m in M] + ["256-256", "killarney"]
        for c, x in enumerate(row, 1):
            ws.cell(r, c, x)
        r += 1
ws.cell(r, 1, "(o) = blurred depth (data/libero_blur_v2/*/depth_blur) for BOTH training and test."); r += 2

# --- robustness summary block on Sheet1 (masked V2 PSNR) ---
RUNS = {"rgb-k_data-v2_in-5frames": "RGB-K", "rgb-d_data-v2_in-5frames": "RGB-D (x)", "rgbd-k_data-v2_in-5frames": "RGB-K-D (x)"}
rows = []
for d, lab in RUNS.items():
    for f in sorted(glob.glob(f"outputs/robustness/{d}/*/per_frame_v2.csv")):
        tag = f.split("/")[-2]
        m = re.match(r"([a-z_]+?)([\d.]*)$", tag)
        perturb, level = m.group(1), (float(m.group(2)) if m.group(2) else None)
        x = pd.read_csv(f)[M].mean()
        rows.append({"model": lab, "ckpt": d, "perturb": perturb, "level": level, **{k: round(x[k], 4) for k in M}})
rb = pd.DataFrame(rows)

DESC = {"kin_noise": "kinematics Gaussian noise, std in cm / deg", "kin_scale": "kinematics multiplied by factor",
        "kin_sync": "kinematics from frame t+shift", "depth_noise": "depth multiplicative noise, relative std",
        "depth_holes": "fraction of depth zeroed in 16 px blocks", "depth_blurred": "blurred depth fed at test only"}
ws.cell(r, 1, "Robustness (RQ4): teammate's in5 seed-13 checkpoints (trained on clean inputs), corrupted at TEST time only. "
              "Masked V2 PSNR; blurred input = 28.61. Full metrics: sheet 'robustness'").font = bold
r += 1
for c, h in enumerate(["perturbation", "model", "clean", "level 1", "level 2", "level 3", "levels", "meaning"], 1):
    ws.cell(r, c, h).font = bold
r += 1
for p in ["kin_noise", "kin_scale", "kin_sync", "depth_noise", "depth_holes", "depth_blurred"]:
    for lab in RUNS.values():
        s = rb[(rb.model == lab) & (rb.perturb == p)].sort_values("level")
        if s.empty:
            continue
        clean = rb[(rb.model == lab) & (rb.perturb == "clean")].psnr_masked.iloc[0]
        vals = list(s.psnr_masked)
        lv = "test-time blur" if p == "depth_blurred" else " / ".join(f"{x:g}" for x in s.level)
        row = [p, lab, clean] + vals + [None] * (3 - len(vals)) + [lv, DESC[p]]
        for c, x in enumerate(row, 1):
            ws.cell(r, c, x)
        r += 1

# --- extra sheets ---
for name in ["c256_per_seed", "robustness"]:
    if name in wb.sheetnames:
        del wb[name]
ps = wb.create_sheet("c256_per_seed")
ps.append(["run", "cfg", "variant", "seed"] + M)
for _, x in run.sort_values(["cfg", "variant", "seed"]).iterrows():
    ps.append([f"{x.variant}_v2_in5_seed{x.seed}_{x.cfg}", x.cfg, x.variant, int(x.seed)] + [round(x[m], 4) for m in M])
ps.append([]); ps.append(["mean ± std over seeds"])
for (cfg, v), g in run.groupby(["cfg", "variant"]):
    ps.append([f"{v}_v2_in5_{cfg}", cfg, v, "mean±std"] + [f"{g[m].mean():.4f} ± {g[m].std():.4f}" for m in M])

rs = wb.create_sheet("robustness")
rs.append(["model", "checkpoint", "perturbation", "level"] + M)
for _, x in rb.sort_values(["perturb", "model", "level"], na_position="first").iterrows():
    rs.append([x.model, x.ckpt, x.perturb, x.level] + [x[m] for m in M])

wb.save(SHEET)
print(agg.round(3)[["psnr_masked", "ssim_masked", "lpips_masked"]].to_string())
print(rb.pivot_table(index=["perturb", "level"], columns="model", values="psnr_masked", dropna=False).round(2).to_string())
