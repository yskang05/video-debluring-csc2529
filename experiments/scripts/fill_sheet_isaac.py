"""Add the Isaac unseen-scene results (2026-11-24) to CSC2529-Final_filled.xlsx.

Adds a block to Sheet1 below the robustness table (masked PSNR / SSIM / LPIPS per scene, mean of 3 seeds)
and a sheet 'isaac_per_seed' (every run x scene, full and masked metrics). Run from the repo root.
"""
import glob

import openpyxl
import pandas as pd
from openpyxl.styles import Font

O = "outputs/isaac_eval"
M: list[str] = ["psnr", "lpips", "ssim", "psnr_masked", "lpips_masked", "ssim_masked"]
SCENES: dict[str, str] = {"isaac_kitchen_with_orange_v2": "Kitchen w/ orange (LIBERO motion)",
                          "isaac_lightwheel_toyroom_v2": "Toyroom (LIBERO motion)",
                          "isaaclab_stack_v2": "Cube stack (new motion)"}
MODELS: list[tuple[str, str, str]] = [  # (run prefix, suffix, label)
    ("rgb", "", "RGB 192-256"), ("rgbd_kinfilm", "", "RGB-K-D (x) 192-256"),
    ("rgb", "_c256", "RGB 256-256"), ("rgbd_kinfilm", "_c256", "RGB-K-D (x) 256-256"),
    ("rgbd_kinfilm", "_c256_dblur", "RGB-K-D (o) 256-256")]

rows = []
for f in glob.glob(f"{O}/blur_input/per_frame_*.csv"):
    d = pd.read_csv(f)
    rows.append(dict(model="Blurred input", run="blur_input", seed=0, scene=d.dataset.iloc[0], **d[M].mean()))
for pre, suf, lab in MODELS:
    for s in (13, 10, 17):
        run = f"{pre}_v2_in5_seed{s}{suf}"
        for f in glob.glob(f"{O}/{run}/per_frame_*.csv"):
            d = pd.read_csv(f)
            rows.append(dict(model=lab, run=run, seed=s, scene=d.dataset.iloc[0].replace("_dblur", ""), **d[M].mean()))
res = pd.DataFrame(rows)
agg = res.groupby(["model", "scene"])[M].agg(["mean", "std"])

wb = openpyxl.load_workbook("CSC2529-Final_filled.xlsx")
ws = wb["Sheet1"]
bold = Font(bold=True)
r = ws.max_row
while r > 1 and all(ws.cell(r, c).value is None for c in range(1, 20)):
    r -= 1
r += 2
ws.cell(r, 1, "Unseen Isaac Sim scenes (test only, no retraining): in5 checkpoints trained on LIBERO v2, mean of 3 seeds "
              "(13/10/17), torch 2.5.1 on the 3090. Masked metrics (rows 0-175). Per seed + full-frame metrics: "
              "sheet 'isaac_per_seed'").font = bold
r += 1
ws.cell(r, 1, "(o) = blurred depth for train AND test; '192-256' = trained on 192 random crops, tested on 256 full frames.")
r += 1
hdr = ["Model"]
for sc in SCENES.values():
    hdr += [f"PSNR_m {sc}", "SSIM_m", "LPIPS_m"]
for c, h in enumerate(hdr, 1):
    ws.cell(r, c, h).font = bold
r += 1
for lab in ["Blurred input"] + [m[2] for m in MODELS]:
    row = [lab]
    for d in SCENES:
        a = agg.loc[(lab, d)]
        row += [round(a[("psnr_masked", "mean")], 4), round(a[("ssim_masked", "mean")], 4), round(a[("lpips_masked", "mean")], 4)]
    for c, x in enumerate(row, 1):
        ws.cell(r, c, x)
    r += 1

if "isaac_per_seed" in wb.sheetnames:
    del wb["isaac_per_seed"]
ps = wb.create_sheet("isaac_per_seed")
ps.append(["model", "run", "seed", "scene"] + M)
for _, x in res.sort_values(["scene", "model", "seed"]).iterrows():
    ps.append([x.model, x.run, int(x.seed), x.scene] + [round(x[m], 4) for m in M])
ps.append([]); ps.append(["mean ± std over seeds"])
for (lab, d), a in agg.iterrows():
    ps.append([lab, "", "mean±std", d] + [f"{a[(m, 'mean')]:.4f} ± {0 if pd.isna(a[(m, 'std')]) else a[(m, 'std')]:.4f}" for m in M])
wb.save("CSC2529-Final_filled.xlsx")
print(agg.xs("mean", axis=1, level=1)[["psnr_masked", "lpips_masked"]].unstack("scene").round(3).to_string())
