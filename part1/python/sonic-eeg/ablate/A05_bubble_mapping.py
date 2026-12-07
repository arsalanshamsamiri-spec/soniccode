"""
SONIC-EEG Ablate A05: can the helmet hear where the bubbles formed, through the skull?

During histotripsy the bubble cloud is loud. Between pulses the helmet's own elements
listen (passive acoustic mapping, PAM). This script puts a short broadband "bubble"
source at several spots, records it on the helmet arc in a 2D ernie slice, then finds
it again two ways:
  * water delay-and-sum: assumes the head is water (what a simple system would do)
  * skull-corrected time reversal: plays the recordings back through the skull model
    (the same idea as Day 6-9 focusing, run backwards)
Spots: the tumour centre, 10 mm toward the skull, 10 mm deeper, 5 mm sideways, and one
inside the scalp/skull (a dangerous stray bubble the helmet must notice).

Run:   python A05_bubble_mapping.py m2m_ernie
Time:  about 2 k-Wave runs per spot (+1 water run), a few minutes each.
Saves: results/A05_bubble_mapping.csv, figures/A05_bubble_mapping.png
"""
import argparse, time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import ablate_common as A

ap = argparse.ArgumentParser()
ap.add_argument("m2m", nargs="?", default="m2m_ernie")
ap.add_argument("--dx", type=float, default=0.4)
ap.add_argument("--plane", default="coronal")
args = ap.parse_args()

from kwave.kgrid import kWaveGrid
from kwave.ksource import kSource
from kwave.ksensor import kSensor
from kwave.kspaceFirstOrder import kspaceFirstOrder
BACKEND = "python"

lab, aff = A.load_ernie(args.m2m)
tc = A.tumor_center(lab); bc, hc = A.head_geometry(lab)
labT = A.add_tumor(lab, tc)
axis = A.nrm(tc - hc)
e1, e2 = A.plane_basis(axis, args.plane)
N = int(round(2 * (A.SHELL_R_MM + 8) / args.dx)); N += N % 2
g, off = A.cut_plane(labT, tc, -e1, e2, N, args.dx)        # row 0 = helmet side
C = np.array([N // 2, N // 2])
ARC, in_head = A.arc_mask(g, args.dx)
if in_head:
    print(f"WARNING: {in_head} helmet cells inside the head")
order = A.sensor_order_2d(BACKEND)
arc_xy = A.mask_coords_in_order(ARC, order)
DX = args.dx * 1e-3
kg = kWaveGrid([N, N], [DX, DX])
dt = 0.3 * DX / 2800.0
Nt = int(np.ceil(1.3 * (A.SHELL_R_MM + 20) * 1e-3 / 1500.0 / dt) * 2); kg.setTime(Nt, dt)
t = np.arange(Nt) * dt
# bubble collapse: broadband pulse, roughly 0.2-1.5 MHz
emit = np.exp(-((t - 3e-6) / 0.5e-6) ** 2) * np.cos(2 * np.pi * 0.8e6 * (t - 3e-6))

# find the skull along the axis to place the 'stray bubble' spot inside bone
col = g[:C[0], C[1]][::-1]
bone_rows = np.nonzero(np.isin(col, A.day6().BONE))[0]
skull_mm = (bone_rows[0] + bone_rows[-1]) / 2 * args.dx if len(bone_rows) else 40.0
SPOTS = {"tumour_centre": (0, 0), "10mm_toward_skull": (-10, 0), "10mm_deeper": (10, 0),
         "5mm_sideways": (0, 5), "stray_in_skull": (-skull_mm, 0)}


def record(spot_rc, water=False):
    s = kSource(); m = np.zeros((N, N), bool); m[tuple(spot_rc)] = True; s.p_mask = m; s.p = emit[None, :]
    rec = np.asarray(kspaceFirstOrder(kg, A.kw_medium(g, water=water), s, kSensor(mask=ARC, record=["p"]),
                                      pml_size=20, quiet=True, backend=BACKEND)["p"])
    return rec if rec.shape[0] == ARC.sum() else rec.T


def das_water(rec, half=50.0, step=1.5, dec=2):
    """Delay-and-sum energy map in water (straight rays, c = 1500), vectorised over elements."""
    r_ = rec[:, ::dec]; dts = dt * dec; L = r_.shape[1]
    ax_ = np.arange(-half, half + step, step)
    E = np.zeros((len(ax_), len(ax_)))
    el_mm = (arc_xy - C) * args.dx
    K = np.arange(len(el_mm))[:, None]
    for i, a_ in enumerate(ax_):
        for j, b_ in enumerate(ax_):
            d = np.hypot(el_mm[:, 0] - a_, el_mm[:, 1] - b_) * 1e-3
            sh = np.round((d - d.min()) / 1500.0 / dts).astype(int)
            idx = np.arange(L - sh.max())
            E[i, j] = (r_[K, idx[None, :] + sh[:, None]].sum(0) ** 2).sum()
    k = np.unravel_index(np.argmax(E), E.shape)
    return np.array([ax_[k[0]], ax_[k[1]]]), E, ax_


def tr_backprop(rec):
    s = kSource(); s.p_mask = ARC; s.p = rec[:, ::-1].astype(np.float32)
    out = kspaceFirstOrder(kg, A.kw_medium(g), s, kSensor(mask=np.ones((N, N), bool), record=["p_max"]),
                           pml_size=20, quiet=True, backend=BACKEND)
    pm = np.asarray(out["p_max"]).reshape((N, N))
    win = np.zeros_like(pm, bool); r = int(round(60 / args.dx))
    win[C[0] - r:C[0] + r, C[1] - r:C[1] + r] = True
    k = np.unravel_index(np.argmax(np.where(win & (g > 0), pm, 0)), pm.shape)
    return (np.array(k) - C) * args.dx, pm


rows, maps = [], {}
for nm, (dr, dc) in SPOTS.items():
    t0 = time.time()
    rc = C + np.round(np.array([dr, dc]) / args.dx).astype(int)
    true = (rc - C) * args.dx
    rec = record(rc)
    das, E, ax_ = das_water(rec)
    trp, pm = tr_backprop(rec)
    maps[nm] = (pm, E, ax_)
    rows.append(dict(spot=nm, true_row_mm=round(true[0], 1), true_col_mm=round(true[1], 1),
                     tissue_label=int(g[tuple(rc)]),
                     water_DAS_error_mm=round(np.hypot(*(das - true)), 2),
                     skull_TR_error_mm=round(np.hypot(*(trp - true)), 2),
                     detected_outside_tumour=bool(np.hypot(*trp) > A.TUMOR_D_MM / 2 + A.MARGIN_MM)))
    print(rows[-1], f"({time.time()-t0:.0f} s)", flush=True)

A.write_csv(A.RES / "A05_bubble_mapping.csv", rows)
fig, axs = plt.subplots(1, len(SPOTS), figsize=(4 * len(SPOTS), 4))
for a, (nm, (pm, E, ax_)) in zip(axs, maps.items()):
    r = int(round(60 / args.dx))
    sub = pm[C[0] - r:C[0] + r, C[1] - r:C[1] + r]
    a.imshow(sub / sub.max(), cmap="magma", extent=[-60, 60, 60, -60])
    a.contour(np.linspace(-60, 60, 2 * r), np.linspace(-60, 60, 2 * r),
              np.isin(g[C[0] - r:C[0] + r, C[1] - r:C[1] + r], A.day6().BONE).astype(float), [0.5], colors="cyan", linewidths=0.5)
    row = next(x for x in rows if x["spot"] == nm)
    a.plot(row["true_col_mm"], row["true_row_mm"], "g+", ms=12)
    a.set_title(f"{nm}\nTR error {row['skull_TR_error_mm']} mm, water {row['water_DAS_error_mm']} mm", fontsize=8)
fig.suptitle("A05 passive bubble mapping through ernie's skull (green + = true bubble)")
fig.tight_layout(); fig.savefig(A.FIG / "A05_bubble_mapping.png", dpi=140); plt.close(fig)
