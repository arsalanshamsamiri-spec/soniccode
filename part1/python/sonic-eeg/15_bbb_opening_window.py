"""
SONIC-EEG Day 15: can the helmet open the blood-brain barrier (BBB) safely?

Uses the Day 9 3D result (focus3d/ernie3d_f0500kHz_z140_ang00_3d.npz): the real pressure
field through ernie's skull for one aim point, 500 kHz, time reversal and naive delays,
scaled so the same array gives 1 MPa in water.

Idea: with microbubbles in the blood, the BBB opens when the local pressure is in a window:
  * below ~MI 0.46 nothing opens (McDannold et al. 2008, Ultrasound Med Biol: the opening
    threshold tracks the mechanical index, about 0.46, from 0.26 to 2 MHz)
  * above ~MI 0.8 bubbles start collapsing violently (inertial cavitation) and tiny bleeds
    become likely. ASSUMPTION: 0.8 is a round number from the rodent literature; change it below.
MI = peak negative pressure (MPa) / sqrt(frequency in MHz). At 500 kHz: 0.46 -> 0.33 MPa, 0.8 -> 0.57 MPa.

The field is linear (k-wave was run linear), so turning the drive up or down just scales it.
The script sweeps the drive and asks: at which drive does the target open, and at which drive
does any brain voxel enter the danger zone? The gap between them is the "safe drive window".

Run:   python 15_bbb_opening_window.py
Saves: results/day15_bbb_window.csv, results/day15_bbb_window.png
No k-wave needed (numpy, scipy, matplotlib).
"""
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ================= SETTINGS =================
F_MHZ = 0.5
MI_OPEN = 0.46          # BBB opening threshold (McDannold 2008)
MI_DANGER = 0.8         # inertial cavitation / bleed risk (assumption, see above)
MI_FDA = 1.9            # FDA diagnostic limit, applies everywhere incl. scalp
TARGET_RADIUS_MM = 2.5  # "the spot we want opened": a small sphere around the aim point
DX_MM = 0.5
DRIVES = np.round(np.arange(0.25, 3.01, 0.05), 2)   # source pressure in water, MPa
# ===========================================
HERE = Path(__file__).resolve().parent
RES = HERE / "results"; RES.mkdir(exist_ok=True)
d = np.load(HERE / "focus3d" / "ernie3d_f0500kHz_z140_ang00_3d.npz")
lab, tgt = d["label"], tuple(d["target"])
BRAIN = np.isin(lab, [1, 2])            # white + gray matter (CSF has no BBB)
SOFT = np.isin(lab, [5, 6, 9, 10])      # scalp, eye, blood, muscle
s = np.sqrt(F_MHZ)
P_OPEN, P_DANGER, P_FDA = MI_OPEN * s, MI_DANGER * s, MI_FDA * s
vox_ml = DX_MM ** 3 / 1000

ii = np.indices(lab.shape)
r_mm = np.sqrt(sum((ii[k] - tgt[k]) ** 2 for k in range(3))) * DX_MM
TARGET = (r_mm <= TARGET_RADIUS_MM) & BRAIN

rows, window = [], {}
for method in ("time_reversal", "naive"):
    p1 = d[method].astype(np.float32)                 # MPa at 1 MPa drive
    for D in DRIVES:
        p = p1 * D
        tgt_open = (p[TARGET] >= P_OPEN).mean()
        opened = BRAIN & (p >= P_OPEN) & (p < P_DANGER)
        danger = BRAIN & (p >= P_DANGER)
        opened_off = opened & (r_mm > 5.0)            # opened more than 5 mm from the aim point
        rows.append(dict(method=method, drive_MPa=D, target_pressure_MPa=round(float(p[tgt]), 3),
                         target_MI=round(float(p[tgt]) / s, 3),
                         pct_target_opened=round(100 * tgt_open, 1),
                         opened_volume_mL=round(opened.sum() * vox_ml, 4),
                         opened_far_from_aim_mL=round(opened_off.sum() * vox_ml, 4),
                         danger_volume_mL=round(danger.sum() * vox_ml, 4),
                         brain_max_MPa=round(float(p[BRAIN].max()), 3),
                         soft_tissue_max_MPa=round(float(p[SOFT].max()), 3),
                         soft_over_FDA=bool(p[SOFT].max() > P_FDA)))
    m = [r for r in rows if r["method"] == method]
    lo = next((r["drive_MPa"] for r in m if r["opened_volume_mL"] > 0), None)      # first BBB opening
    hi = next((r["drive_MPa"] for r in m if r["danger_volume_mL"] > 0), None)     # first brain voxel in danger
    hs = next((r["drive_MPa"] for r in m if r["soft_tissue_max_MPa"] >= P_DANGER), None)  # scalp vessels in danger
    window[method] = (lo, hi, hs)

with open(RES / "day15_bbb_window.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

# ---------------- summary ----------------
print(f"Thresholds at {F_MHZ*1000:.0f} kHz: open {P_OPEN:.3f} MPa, danger {P_DANGER:.3f} MPa, FDA {P_FDA:.3f} MPa")
for method, (lo, hi, hs) in window.items():
    print(f"  {method:<14} BBB first opens at drive {lo} MPa | first brain danger at {hi} MPa | "
          f"scalp reaches danger pressure at {hs} MPa"
          + (f" | brain-only window ratio {hi/lo:.2f}x" if lo and hi else ""))
    if lo and hi:
        m = [r for r in rows if r["method"] == method and lo <= r["drive_MPa"] < hi]
        best = max(m, key=lambda r: r["opened_volume_mL"])
        print(f"      largest safe opening per spot: {1000*best['opened_volume_mL']:.0f} uL at drive {best['drive_MPa']} MPa"
              f" ({1000*best['opened_far_from_aim_mL']:.0f} uL of it more than 5 mm from the aim point; aim point itself"
              f" at {best['target_pressure_MPa']} MPa = {'OPEN' if best['target_pressure_MPa'] >= P_OPEN else 'NOT open'})")

# ---------------- figure ----------------
lo, hi, hs = window["time_reversal"]
D_show = round(hi - 0.05, 2) if hi else 1.0
p = d["time_reversal"].astype(np.float32) * D_show
fig, axs = plt.subplots(1, 3, figsize=(17, 5.4))
for a, (sl, ttl) in zip(axs[:2], [(np.s_[:, :, tgt[2]], "beam / left-right"), (np.s_[:, tgt[1], :], "beam / up-down")]):
    z = np.zeros(p[sl].shape)
    z[(p[sl] >= P_OPEN * 0.5)] = 1
    z[(p[sl] >= P_OPEN) & BRAIN[sl]] = 2
    z[(p[sl] >= P_DANGER) & ~np.isin(lab[sl], [4, 7, 8])] = 3   # bone has no blood vessels with bubbles
    cm = matplotlib.colors.ListedColormap(["#f2f2f2", "#cfd8e3", "#2a9d8f", "#d62828"])
    ext = [-lab.shape[1] / 2 * DX_MM, lab.shape[1] / 2 * DX_MM, lab.shape[0] * DX_MM, 0]
    a.imshow(z, cmap=cm, vmin=0, vmax=3, extent=ext, interpolation="nearest")
    a.contour(np.linspace(ext[0], ext[1], z.shape[1]), np.linspace(0, ext[2], z.shape[0]),
              np.isin(lab[sl], [4, 7, 8]).astype(float), levels=[0.5], colors="k", linewidths=0.7)
    a.contour(np.linspace(ext[0], ext[1], z.shape[1]), np.linspace(0, ext[2], z.shape[0]),
              BRAIN[sl].astype(float), levels=[0.5], colors="#888", linewidths=0.5, linestyles=":")
    a.set_title(f"Drive {D_show} MPa, {ttl}\nteal = BBB opens, red = bubble danger (brain or scalp), grey = over half the opening pressure")
    a.set_xlabel("mm"); a.set_ylabel("depth from array (mm)")
a = axs[2]
for method, c in (("time_reversal", "#2a9d8f"), ("naive", "#e76f51")):
    m = [r for r in rows if r["method"] == method]
    x = [r["drive_MPa"] for r in m]
    a.plot(x, [1000 * r["opened_volume_mL"] for r in m], c=c, lw=2, label=f"{method}: brain opened (uL)")
    a.plot(x, [1000 * r["danger_volume_mL"] for r in m], c=c, lw=1.5, ls="--", label=f"{method}: brain in danger (uL)")
    l, h, hs_ = window[method]
    if l and h: a.axvspan(l, h, color=c, alpha=0.12)
    if hs_: a.axvline(hs_, c=c, ls=":", lw=1.2, label=f"{method}: scalp reaches danger")
a.set_xlabel("drive (MPa in water)"); a.set_ylabel("volume (microlitres)"); a.set_ylim(0, 120)
a.set_title("Safe drive window (shaded): BBB opens, no brain in danger")
a.legend(fontsize=8, loc="center right")
fig.tight_layout(); fig.savefig(RES / "day15_bbb_window.png", dpi=130); plt.close(fig)
print("Saved results/day15_bbb_window.csv and .png")
