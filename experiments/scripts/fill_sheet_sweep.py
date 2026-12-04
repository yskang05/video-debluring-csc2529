"""Append the killarney input-length sweep (36 runs) to the team metrics sheet -> CSC2529-Final_filled.xlsx."""
import glob
import openpyxl, pandas as pd
from openpyxl.styles import Font
fs = glob.glob("outputs/sweep_in_c192/*_v2_in*_seed*/clean/per_frame.csv")
df = pd.concat([pd.read_csv(f) for f in fs])
M = ["psnr", "lpips", "ssim", "psnr_masked", "lpips_masked", "ssim_masked"]
run = df.groupby(["variant", "in_len", "seed"])[M].mean().reset_index()
agg = run.groupby(["variant", "in_len"])[M].agg(["mean", "std"])
LAB = {"rgb": "RGB", "rgbd": "RGB-D (x)", "rgb_kinfilm": "RGB-K", "rgbd_kinfilm": "RGB-K-D (x)"}
wb = openpyxl.load_workbook("CSC2529-Final.xlsx"); ws = wb["Sheet1"]
r = ws.max_row + 2
while ws.cell(r - 2, 1).value is None and r > 3: r -= 1  # first empty row after the data (+1 gap row)
r = max(r, 7)
ws.cell(r, 1, "Input-length sweep (RQ2): mean of 3 seeds (13/10/17), killarney L40S, last ckpt, V2 test only").font = Font(bold=True)
ws.cell(r, 19, "std over seeds: see sheet 'sweep_per_seed'"); r += 1
for v in ["rgb", "rgbd", "rgb_kinfilm", "rgbd_kinfilm"]:
    for n in [3, 5, 7]:
        a = agg.loc[(v, n)]
        row = [f"{v}_v2_in{n}_seed13-10-17", LAB[v], "v2", n] + [None] * 6 + [round(a[(m, "mean")], 4) for m in M] + ["192-256", "killarney"]
        for c, x in enumerate(row, 1): ws.cell(r, c, x)
        r += 1
r += 1
ws.cell(r, 1, "Note: same in5 checkpoints evaluated on killarney L40S give masked V2 PSNR RGB 31.63 / RGB-K 32.21 / RGB-D 32.70 / RGB-K-D 33.03 "
              "(vs 3090 rows above: depth models differ 0.07-0.17 dB from fp16 AMP numerics; RGB/RGB-K identical).")
ps = wb.create_sheet("sweep_per_seed")
cols = ["run", "variant", "in_len", "seed"] + M
ps.append(cols)
for _, x in run.sort_values(["variant", "in_len", "seed"]).iterrows():
    ps.append([f"{x.variant}_v2_in{x.in_len}_seed{x.seed}", x.variant, int(x.in_len), int(x.seed)] + [round(x[m], 4) for m in M])
ps.append([]); ps.append(["mean ± std over seeds"])
for (v, n), a in agg.iterrows():
    ps.append([f"{v}_v2_in{n}", v, n, "mean±std"] + [f"{a[(m,'mean')]:.4f} ± {a[(m,'std')]:.4f}" for m in M])
wb.save("CSC2529-Final_filled.xlsx")
print(r)
