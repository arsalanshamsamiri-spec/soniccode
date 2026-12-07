"""SONIC-EEG Day 14: one summary figure (thickness error + focusing) from the Day 13 and Day 14 CSVs.
Run: python 18_day14_summary.py   Out: learned_echo/day14_summary.png, results/day14_summary.csv"""
import csv
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
HERE = Path(__file__).resolve().parent; R = HERE / "results"
rd = lambda f: list(csv.DictReader(open(R / f)))
d13, ct, d14, th = rd("day13_echo_mapping.csv"), rd("day13c_ct_skull.csv"), rd("day14_focusing.csv"), rd("day14_thickness.csv")
RUNS = [("ernie_f0500kHz_z140_ang00", "Oz, straight"), ("ernie_f0500kHz_z155_ang00", "Higher, straight"),
        ("ernie_f0500kHz_z125_ang00", "Inion, straight"), ("ernie_f0500kHz_z140_ang25", "Oz, tilted"),
        ("ernie_f0500kHz_z125_ang25", "Inion, tilted"), ("ernie_f0500kHz_z155_ang25", "Higher, tilted")]
def get(rows, run, meth, key="pressure_at_target_pct_of_water"):
    return float([r for r in rows if r["run"] == run and r["method"] == meth][0][key])
METHODS = [("Naive (skull ignored)", lambda r: get(d13, r, "naive"), "#bbbbbb"),
           ("Day 13 echo picker", lambda r: get(d13, r, "echo1200_TR"), "#8c8c8c"),
           ("Day 14 learned echo map", lambda r: get(d14, r, "learned_echo_trees_TR"), "#d0632b"),
           ("Layered skull, perfect thickness", lambda r: get(d14, r, "layered_true_skull_TR"), "#e9b44c"),
           ("CT skull model", lambda r: get(ct, r, "ct_skull_TR"), "#3a7bd5"),
           ("Full truth (oracle)", lambda r: get(d13, r, "oracle_TR"), "#1d3557")]
tab = {name: [f(r) for r, _ in RUNS] for name, f, _ in METHODS}
with open(R / "day14_summary.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["method"] + [lab for _, lab in RUNS] + ["mean"])
    for k, v in tab.items(): w.writerow([k] + v + [round(np.mean(v), 1)])
fig, ax = plt.subplots(1, 2, figsize=(17, 6), gridspec_kw=dict(width_ratios=[1, 2.2]))
th_t = {r["run"]: float(r["thickness_mae_mm"]) for r in th if r["model"] == "trees" and r["set"].startswith("test")}
import glob
d13mae = {}
for f in glob.glob(str(HERE / "echo_map" / "*_estimate.npz")):
    d = np.load(f); d13mae[Path(f).stem.replace("_estimate", "")] = np.abs(d["est_1200k"][:, 2] - d["truth"][:, 3]).mean()
x = np.arange(len(RUNS)); b = 0.38
ax[0].bar(x - b / 2, [d13mae[r] for r, _ in RUNS], b, color="#8c8c8c", label="Day 13 echo picker")
ax[0].bar(x + b / 2, [th_t[r] for r, _ in RUNS], b, color="#d0632b", label="Day 14 learned (boosted trees)")
ax[0].axhline(0.5, color="k", ls="--", lw=1); ax[0].text(-0.4, 0.55, "needed for good focusing (Day 13b): 0.5 mm", fontsize=8)
ax[0].set_xticks(x, [lab for _, lab in RUNS], rotation=30, ha="right"); ax[0].set_ylabel("bone thickness error, mean |error| (mm)")
ax[0].set_title("How well the echoes measure bone thickness"); ax[0].legend(fontsize=8)
bw = 0.13
for i, (name, _, col) in enumerate(METHODS):
    ax[1].bar(x + (i - 2.5) * bw, tab[name], bw, color=col, label=f"{name} (mean {np.mean(tab[name]):.0f}%)")
ax[1].set_xticks(x, [lab for _, lab in RUNS]); ax[1].set_ylabel("pressure at 45 mm target (% of water-only)")
ax[1].set_title("Focusing through the real ernie slice with each skull map"); ax[1].legend(fontsize=8, ncol=2, loc="upper left")
ax[1].set_ylim(0, 70)
fig.suptitle("Day 14 | a model trained only on 241 random skulls cuts the thickness error by ~40%, but focusing still needs ~0.5 mm")
fig.tight_layout(); fig.savefig(HERE / "learned_echo" / "day14_summary.png", dpi=130)
for k, v in tab.items(): print(f"{k:35s}", v, round(np.mean(v), 1))
