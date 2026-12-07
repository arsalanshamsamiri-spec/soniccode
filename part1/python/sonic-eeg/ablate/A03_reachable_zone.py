"""
SONIC-EEG Ablate A03: where in the brain can the helmet kill a tumour?

For a grid of targets in one slice of ernie (coronal through the tumour by default),
the helmet is re-centred on each target (its geometric focus on the target, axis pointing
outward through the nearest scalp), and a 2D time-reversal beam is fired through the
real skull. Each target gets:
    T2D   = pressure at the target / pressure in water (same helmet arc)
    p_el  = element pressure needed for 26 MPa = 26 / (T x G)
G is the 3D helmet focal gain (Rayleigh, from the shell layout). If A02 has been run,
T2D is scaled so the tumour target matches the 3D transmission (2D slices lose sound
differently from 3D, so the 3D run is the anchor).

The headline figure: brain coloured by element pressure needed; green where the helmet
can reach 26 MPa with elements under ELEMENT_LIMIT_MPA, amber where it needs nanodroplets,
red where it can't.

Run:   python A03_reachable_zone.py m2m_ernie                    (10 mm grid, coronal)
       python A03_reachable_zone.py m2m_ernie --step 15 --plane axial --max 20
Time:  2 k-Wave runs per target, about 1-4 min each on a laptop (python backend).
Saves: results/A03_reachable_<plane>.csv, figures/A03_reachable_<plane>.png
"""
import argparse, time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import csv

import ablate_common as A

ap = argparse.ArgumentParser()
ap.add_argument("m2m", nargs="?", default="m2m_ernie")
ap.add_argument("--plane", default="coronal", choices=["coronal", "axial", "sagittal"])
ap.add_argument("--step", type=float, default=10.0, help="target spacing, mm")
ap.add_argument("--dx", type=float, default=0.5, help="grid, mm")
ap.add_argument("--max", type=int, default=0, help="stop after this many targets (0 = all)")
ap.add_argument("--element-limit", type=float, default=1.0, help="MPa an element can make (estimate)")
args = ap.parse_args()

from kwave.kgrid import kWaveGrid
from kwave.ksource import kSource
from kwave.ksensor import kSensor
from kwave.kspaceFirstOrder import kspaceFirstOrder
BACKEND = "python"

lab, aff = A.load_ernie(args.m2m)
tc = A.tumor_center(lab)
bc, hc = A.head_geometry(lab)
labT = A.add_tumor(lab, tc)
axis0 = A.nrm(tc - hc)
e1, e2 = A.plane_basis(axis0, args.plane)
nvec = np.cross(e1, e2)

# helmet focal gain (3D, water)
pos, _ = A.helmet_layout(axis0, A.eeg_directions(args.m2m, tc, aff))
G3 = abs(A.rayleigh_field(pos, A.EL_D_MM, np.zeros(3), np.zeros((1, 3)))[0])
calib = 1.0

N = int(round(2 * (A.SHELL_R_MM + 8) / args.dx)); N += N % 2
DX = args.dx * 1e-3
kg = kWaveGrid([N, N], [DX, DX])
dt = 0.3 * DX / 2800.0
Nt = int(np.ceil(1.6 * N * DX / 1500.0 / dt)); kg.setTime(Nt, dt)
t = np.arange(Nt) * dt
ramp = np.clip(t / (3 / A.F0), 0, 1)
C = (N // 2, N // 2)


def beam(g, mask, phases, water=False):
    s = kSource(); s.p_mask = mask
    s.p = ramp[None, :] * np.sin(2 * np.pi * A.F0 * t[None, :] + phases[:, None])
    out = kspaceFirstOrder(kg, A.kw_medium(g, water=water), s, kSensor(mask=np.ones((N, N), bool), record=["p_max"]),
                           pml_size=20, quiet=True, backend=BACKEND)
    return np.asarray(out["p_max"]).reshape((N, N))


def tr_phases(g, mask):
    s = kSource(); m = np.zeros((N, N), bool); m[C] = True; s.p_mask = m
    s.p = (ramp * np.sin(2 * np.pi * A.F0 * t))[None, :]
    rec = np.asarray(kspaceFirstOrder(kg, A.kw_medium(g), s, kSensor(mask=mask, record=["p"]),
                                      pml_size=20, quiet=True, backend=BACKEND)["p"])
    if rec.shape[0] != mask.sum():
        rec = rec.T
    win = t > t[-1] - 20 / A.F0
    return -np.angle((rec[:, win] * np.exp(-1j * 2 * np.pi * A.F0 * t[win])[None, :]).sum(1))


# targets: brain voxels in the slice through the tumour, on a grid
span = np.arange(-90, 91, args.step)
targets = []
for a_ in span:
    for b_ in span:
        p = tc + a_ * e1 + b_ * e2
        ij = tuple(np.round(p).astype(int))
        if all(0 <= ij[k] < lab.shape[k] for k in range(3)) and lab[ij] in (1, 2):
            targets.append((a_, b_, p))
# tumour first, so it can anchor the calibration
targets.sort(key=lambda x: np.hypot(x[0], x[1]))
if args.max:
    targets = targets[: args.max]
print(f"{len(targets)} targets in the {args.plane} slice; helmet gain G = {G3:.1f}")

# 2D water reference (translation invariant: one run)
g0 = np.zeros((N, N), np.int16)
arc0, _ = A.arc_mask(g0, args.dx)
pw = beam(g0, arc0, np.zeros(arc0.sum()), water=True)
# geometric phases are all equal on a circle around the centre, so zeros = focused
p_water = pw[C]

a02 = A.RES / "A02_full_helmet_3d.csv"
T3D = None
if a02.exists():
    for r in csv.DictReader(open(a02)):
        if r["method"] == "time_reversal":
            T3D = float(r["transmission_T"])

rows = []
t_all = time.time()
for i, (a_, b_, p) in enumerate(targets):
    # helmet axis for this target: outward through the nearest point of the head surface, in-plane
    ax_t = A.nrm(p - hc); ax_t = A.nrm(ax_t - (ax_t @ nvec) * nvec)
    f1 = ax_t; f2 = np.cross(nvec, f1)
    g, off = A.cut_plane(labT, p, -f1, f2, N, args.dx)      # row 0 = outward side (helmet)
    mask, in_head = A.arc_mask(g, args.dx)
    if in_head > 0:
        rows.append(dict(a_mm=a_, b_mm=b_, T2D="", note=f"helmet hits head ({in_head} voxels)"))
        continue
    t0 = time.time()
    ph = tr_phases(g, mask)
    pf = beam(g, mask, ph)
    T2 = pf[C] / p_water
    if i == 0 and T3D:
        calib = T3D / T2
        print(f"  calibration to 3D (A02): x{calib:.2f}")
    T = T2 * calib
    pk = np.unravel_index(np.argmax(np.where(np.isin(g, [1, 2, 20]), pf, 0)), pf.shape)
    miss = np.hypot(pk[0] - C[0], pk[1] - C[1]) * args.dx
    depth = (np.argmax(g[:C[0] + 1, C[1]][::-1] == 0) if (g[:C[0] + 1, C[1]] == 0).any() else 0) * args.dx
    rows.append(dict(a_mm=a_, b_mm=b_, x=round(p[0], 1), y=round(p[1], 1), z=round(p[2], 1),
                     depth_from_scalp_mm=round(depth, 1), T2D=round(T2, 4), T_used=round(T, 4),
                     focus_miss_mm=round(miss, 1),
                     element_MPa_26=round(A.P_INTRINSIC_MPA / (T * G3), 3),
                     element_MPa_nanodroplet=round(A.P_NANODROP_MPA / (T * G3), 3), note=""))
    print(f"  [{i+1}/{len(targets)}] ({a_:+.0f},{b_:+.0f}) mm  T={T:.3f}  element {rows[-1]['element_MPa_26']} MPa  "
          f"miss {miss:.1f} mm  ({time.time()-t0:.0f} s)", flush=True)

A.write_csv(A.RES / f"A03_reachable_{args.plane}.csv", rows)

# ---- figure ----
gS, offS = A.cut_plane(labT, tc, e1, e2, int(200 / 1.0), 1.0)
fig, ax = plt.subplots(figsize=(8, 8))
ax.imshow(np.isin(gS, A.day6().BONE).T * 0.5 + np.isin(gS, [1, 2]).T * 0.2, cmap="gray_r",
          extent=[offS[0], offS[-1], offS[-1], offS[0]])
ok = [r for r in rows if r.get("element_MPa_26") not in ("", None)]
for r in ok:
    v = r["element_MPa_26"]; vn = r["element_MPa_nanodroplet"]
    col = "#2e9d4a" if v <= args.element_limit else ("#e0a020" if vn <= args.element_limit else "#d1453b")
    ax.scatter(r["a_mm"], r["b_mm"], s=110, c=col, edgecolors="k", linewidths=0.4)
ax.add_patch(plt.Circle((0, 0), A.TUMOR_D_MM / 2, fill=False, ec="lime", lw=1.5))
ax.set_title(f"A03 where the helmet can kill a tumour ({args.plane} slice)\n"
             f"green: 26 MPa with elements under {args.element_limit} MPa | amber: needs nanodroplets | red: out of reach",
             fontsize=9)
ax.set_xlabel("mm along helmet axis direction"); ax.set_ylabel("mm across")
fig.tight_layout(); fig.savefig(A.FIG / f"A03_reachable_{args.plane}.png", dpi=150); plt.close(fig)
print(f"Done in {(time.time()-t_all)/60:.0f} min. Saved results/A03_reachable_{args.plane}.csv")
