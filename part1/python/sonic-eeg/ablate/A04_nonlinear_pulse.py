"""
SONIC-EEG Ablate A04: real histotripsy pulses, with nonlinear sound.

Everything before this was linear and continuous-wave. Histotripsy uses 1-2 cycle pulses
that steepen into shocks at tens of MPa. This script:
  1. sends a 2-cycle pulse from the tumour and records it on the helmet arc (2D slice),
  2. time-reverses each recording (true pulsed time reversal), sets every element to the
     same peak drive (real elements all get the same voltage), and fires it back,
  3. repeats at several drive levels, linear and nonlinear (BonA), and records the
     peak NEGATIVE pressure at the tumour (that is what makes bubbles).
Result: the drive needed for -26 MPa with and without nonlinearity. Their ratio is the
correction to apply to the linear element pressures from A01-A03.

Uses a 2D box around the tumour with the helmet on the walls (like A02) so the grid can
be fine enough for harmonics (default 0.15 mm, good to about the 3rd harmonic).

Run:   python A04_nonlinear_pulse.py m2m_ernie
       python A04_nonlinear_pulse.py m2m_ernie --dx 0.2 --drives 0.5 1 2 4
Time:  about 20-60 min per run on a laptop; 1 recording + 2 x len(drives) runs.
Saves: results/A04_nonlinear.csv, figures/A04_nonlinear.png
"""
import argparse, time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import ablate_common as A

ap = argparse.ArgumentParser()
ap.add_argument("m2m", nargs="?", default="m2m_ernie")
ap.add_argument("--dx", type=float, default=0.15)
ap.add_argument("--box", type=float, default=120.0)
ap.add_argument("--plane", default="coronal")
ap.add_argument("--drives", type=float, nargs="+", default=[0.5, 1.0, 2.0, 3.0],
                help="peak source pressure on the walls, MPa")
args = ap.parse_args()

from kwave.kgrid import kWaveGrid
from kwave.ksource import kSource
from kwave.ksensor import kSensor
from kwave.kspaceFirstOrder import kspaceFirstOrder
BACKEND = "python"
BONA = {0: 5.0, 1: 6.6, 2: 6.6, 3: 5.0, 4: 7.0, 5: 7.0, 6: 6.0, 7: 7.0, 8: 7.0, 9: 6.1, 10: 7.0, 20: 6.6, 21: 5.5}

lab, aff = A.load_ernie(args.m2m)
tc = A.tumor_center(lab); bc, hc = A.head_geometry(lab)
labT = A.add_tumor(lab, tc)
axis = A.nrm(tc - hc)
e1, e2 = A.plane_basis(axis, args.plane)
N = int(round(args.box / args.dx)); N += N % 2
g, off = A.cut_plane(labT, tc, -e1, e2, N, args.dx)        # row 0 = helmet side
C = (N // 2, N // 2)
DX = args.dx * 1e-3

# helmet on the walls: water voxels 2 cells in, inside the cone seen from the tumour
X, Y = np.meshgrid(off, off, indexing="ij")
wall = np.zeros((N, N), bool); wall[2, 2:-2] = wall[-3, 2:-2] = True; wall[2:-2, 2] = wall[2:-2, -3] = True
cone = np.degrees(np.abs(np.arctan2(Y, -X))) <= A.SHELL_HALF_ANGLE
SRC = wall & cone & (g == 0)
print(f"A04: grid {N}^2 at {args.dx} mm, {SRC.sum()} source cells, {(wall & cone & (g > 0)).sum()} wall cells inside head")

order = A.sensor_order_2d(BACKEND)
kg = kWaveGrid([N, N], [DX, DX])
dt = 0.25 * DX / 2800.0
Nt = int(np.ceil(1.5 * np.sqrt(2) * N * DX / 1500.0 / dt)); kg.setTime(Nt, dt)
t = np.arange(Nt) * dt
pulse_len = A.PULSE_CYCLES / A.F0
pulse = np.sin(2 * np.pi * A.F0 * t) * (t < pulse_len) * np.sin(np.pi * t / pulse_len) ** 2

sens_t = np.zeros((N, N), bool)
r = int(round(4 / args.dx))
sens_t[C[0] - r:C[0] + r + 1, C[1] - r:C[1] + r + 1] = True    # 8 mm square around the tumour centre


def medium(nonlinear):
    if not nonlinear:
        return A.kw_medium(g)
    B = np.zeros(g.shape, np.float32)
    for k_, v in BONA.items():
        B[g == k_] = v
    return A.kw_medium(g, bona=B)


# 1) record the pulse from the tumour
t0 = time.time()
s = kSource(); m = np.zeros((N, N), bool); m[C] = True; s.p_mask = m; s.p = pulse[None, :]
rec = np.asarray(kspaceFirstOrder(kg, medium(False), s, kSensor(mask=SRC, record=["p"]),
                                  pml_size=20, quiet=True, backend=BACKEND)["p"])
if rec.shape[0] != SRC.sum():
    rec = rec.T
print(f"  recording done ({time.time()-t0:.0f} s)")
tr = rec[:, ::-1].copy()
tr /= np.abs(tr).max(1, keepdims=True) + 1e-30                  # equal peak drive per element
# trim leading silence so the pulse arrives within the simulated time
lead = np.argmax(np.abs(tr).max(0) > 1e-3)
tr = np.roll(tr, -lead, axis=1)

rows = []
for nl in (False, True):
    for drv in args.drives:
        t0 = time.time()
        s = kSource(); s.p_mask = SRC; s.p = (tr * drv * 1e6).astype(np.float32)
        out = np.asarray(kspaceFirstOrder(kg, medium(nl), s, kSensor(mask=sens_t, record=["p"]),
                                          pml_size=20, quiet=True, backend=BACKEND)["p"])
        if out.shape[0] != sens_t.sum():
            out = out.T
        pneg = -out.min(1) / 1e6; ppos = out.max(1) / 1e6
        crd = A.mask_coords_in_order(sens_t, order)
        k = np.argmax(pneg)
        shift = np.hypot(*(crd[k] - np.array(C))) * args.dx
        rows.append(dict(nonlinear=nl, drive_MPa=drv, peak_negative_MPa=round(pneg.max(), 2),
                         peak_positive_MPa=round(ppos.max(), 2), asymmetry=round(ppos.max() / pneg.max(), 2),
                         neg_peak_shift_mm=round(shift, 2)))
        print(f"  {'nonlinear' if nl else 'linear   '} drive {drv} MPa -> p- {pneg.max():.1f} MPa, p+ {ppos.max():.1f} MPa "
              f"({time.time()-t0:.0f} s)", flush=True)

# drive needed for -26 MPa (interpolate)
res = {}
for nl in (False, True):
    d = np.array([r_["drive_MPa"] for r_ in rows if r_["nonlinear"] == nl])
    p = np.array([r_["peak_negative_MPa"] for r_ in rows if r_["nonlinear"] == nl])
    res[nl] = float(np.interp(A.P_INTRINSIC_MPA, p, d)) if p.max() >= A.P_INTRINSIC_MPA else float("nan")
corr = res[True] / res[False] if np.isfinite(res[True]) and np.isfinite(res[False]) else float("nan")
rows.append(dict(nonlinear="summary", drive_MPa="", peak_negative_MPa="",
                 drive_for_26_linear=round(res[False], 3), drive_for_26_nonlinear=round(res[True], 3),
                 nonlinear_correction=round(corr, 3)))
A.write_csv(A.RES / "A04_nonlinear.csv", rows)
print(f"Drive for -26 MPa: linear {res[False]:.2f}, nonlinear {res[True]:.2f} MPa -> correction x{corr:.2f}"
      " (if nan: raise --drives so the top drive passes 26 MPa)")

fig, ax = plt.subplots(figsize=(6, 4.5))
for nl, c in ((False, "#4a7bd1"), (True, "#d1564a")):
    d = [r_["drive_MPa"] for r_ in rows if r_["nonlinear"] == nl]
    p = [r_["peak_negative_MPa"] for r_ in rows if r_["nonlinear"] == nl]
    ax.plot(d, p, "o-", c=c, label="nonlinear" if nl else "linear")
ax.axhline(A.P_INTRINSIC_MPA, ls="--", c="k"); ax.text(min(args.drives), A.P_INTRINSIC_MPA * 1.03, "26 MPa threshold", fontsize=8)
ax.set_xlabel("wall source drive (MPa)"); ax.set_ylabel("peak negative pressure at tumour (MPa)")
ax.set_title("A04 pulsed time reversal through ernie's skull"); ax.legend()
fig.tight_layout(); fig.savefig(A.FIG / "A04_nonlinear.png", dpi=150); plt.close(fig)
