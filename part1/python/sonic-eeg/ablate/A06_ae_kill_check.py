"""
SONIC-EEG Ablate A06: can acoustoelectric imaging tell that the tumour was destroyed?

Idea (new, untested): histotripsy turns tumour tissue into liquid, which should conduct
electricity differently. Push a small safe current (1 mA) between two EEG electrodes on
either side of the tumour, then scan the helmet focus (imaging mode, about 1 MPa in brain)
across the tumour before and after treatment. The acoustoelectric (AE) voltage at the same
electrode pair is

    V_AE(focus) = K * sum_r  P(r - focus) * sigma(r) * |grad V(r)|^2 * dV / I

(reciprocity: the measuring pair is the injecting pair). P is complex (carrier phase
included, so smooth regions cancel as in Day 7b). A change at the lesion means "killed".

Steps: 1) solve the current flow in ernie (finite volumes, SimNIBS conductivities) for the
tumour, and for the lesion at several conductivities; 2) helmet focus from the Rayleigh
model; 3) scan maps; 4) time needed to see the change at SNR 3 with the Day 8 noise.

Run:   python A06_ae_kill_check.py m2m_ernie                 (2 mm current grid, fast)
       python A06_ae_kill_check.py m2m_ernie --res 1          (1 mm, better edges, slower)
Needs: scipy; pyamg (pip install pyamg) makes the solve much faster but is optional.
Saves: results/A06_ae_kill_check.csv, figures/A06_ae_kill_check.png
"""
import argparse, time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import ndimage, sparse
from scipy.sparse.linalg import cg
from scipy.signal import fftconvolve

import ablate_common as A

ap = argparse.ArgumentParser()
ap.add_argument("m2m", nargs="?", default="m2m_ernie")
ap.add_argument("--res", type=float, default=2.0, help="current-flow grid, mm")
ap.add_argument("--lesion-d", type=float, default=20.0, help="liquefied lesion diameter, mm")
ap.add_argument("--sigmas", type=float, nargs="+", default=[0.5, 1.0, 1.5], help="lesion conductivities to test, S/m")
ap.add_argument("--current-ma", type=float, default=1.0)
ap.add_argument("--p-brain", type=float, default=1.0, help="imaging pressure in brain, MPa")
ap.add_argument("--duty", type=float, default=0.1, help="imaging duty cycle")
ap.add_argument("--noise", type=float, default=6.344, help="nV/sqrt(Hz), Day 8 noise budget")
ap.add_argument("--k", type=float, default=0.034, help="acoustoelectric constant, %%/MPa")
args = ap.parse_args()

lab, aff = A.load_ernie(args.m2m)
tc = A.tumor_center(lab); bc, hc = A.head_geometry(lab)
axis = A.nrm(tc - hc)

# ---------------- conductivity grid ----------------
z = 1.0 / args.res
labR = ndimage.zoom(lab, z, order=0) if args.res != 1 else lab
tcR = tc * z
gi = np.indices(labR.shape).reshape(3, -1).T
dist = np.linalg.norm(gi - tcR, axis=1).reshape(labR.shape) * args.res
tumour = (dist <= A.TUMOR_D_MM / 2) & np.isin(labR, [1, 2, 3])
lesion = (dist <= args.lesion_d / 2) & tumour


def sigma_map(sig_lesion=None):
    s = np.zeros(labR.shape, np.float64)
    for k_, v in A.SIGMA.items():
        s[labR == k_] = v
    s[tumour] = A.SIGMA_TUMOR
    if sig_lesion is not None:
        s[lesion] = sig_lesion
    return s


# electrodes: scalp points on either side of the tumour, perpendicular to the helmet axis
side = A.nrm(np.cross(axis, [0, 1.0, 0]))
if np.linalg.norm(np.cross(axis, [0, 1.0, 0])) < 0.2:
    side = A.nrm(np.cross(axis, [1.0, 0, 0]))
head = labR > 0
outer = head & ~ndimage.binary_erosion(head)


def electrode(direction):
    p = tcR.copy()
    for _ in range(400):
        q = p + direction * 0.5
        if not head[tuple(np.clip(np.round(q).astype(int), 0, np.array(labR.shape) - 1))]:
            break
        p = q
    d = np.linalg.norm(gi - p, axis=1).reshape(labR.shape) * args.res
    return outer & (d <= 6.0)


E_plus, E_minus = electrode(side), electrode(-side)
print(f"A06: grid {labR.shape} at {args.res} mm; electrodes {E_plus.sum()} + {E_minus.sum()} voxels")


def solve(sig):
    """Finite-volume Laplace solve: V = 1 on E+, 0 on E-, insulated outside the head."""
    inside = sig > 0
    idx = -np.ones(sig.shape, np.int64); idx[inside] = np.arange(inside.sum())
    n = inside.sum()
    rows, cols, vals = [], [], []
    diag = np.zeros(n); b = np.zeros(n)
    fixed = E_plus | E_minus
    Vfix = np.where(E_plus, 1.0, 0.0)
    for ax_ in range(3):
        a = [slice(None)] * 3; c = [slice(None)] * 3
        a[ax_] = slice(0, -1); c[ax_] = slice(1, None)
        a, c = tuple(a), tuple(c)
        both = inside[a] & inside[c]
        s1, s2 = sig[a][both], sig[c][both]
        gface = 2 * s1 * s2 / (s1 + s2) * args.res * 1e-3            # conductance (S) of one face
        i1, i2 = idx[a][both], idx[c][both]
        f1, f2 = fixed[a][both], fixed[c][both]
        v1, v2 = Vfix[a][both], Vfix[c][both]
        for (p_, q_, fp, fq, vq) in ((i1, i2, f1, f2, v2), (i2, i1, f2, f1, v1)):
            free = ~fp
            np.add.at(diag, p_[free], gface[free])
            m = free & ~fq
            rows.append(p_[m]); cols.append(q_[m]); vals.append(-gface[m])
            m2 = free & fq
            np.add.at(b, p_[m2], gface[m2] * vq[m2])
    fx = fixed[inside]
    diag[fx] = 1.0; b[fx] = Vfix[inside][fx]
    M = sparse.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))
    M = M + sparse.diags(diag)
    t0 = time.time()
    try:
        import pyamg
        x = pyamg.ruge_stuben_solver(M.tocsr()).solve(b, tol=1e-8, accel="cg")
    except ImportError:
        x, info = cg(M, b, rtol=1e-8, maxiter=20000, M=sparse.diags(1 / M.diagonal()))
    V = np.zeros(sig.shape); V[inside] = x
    # current through E+ (sum over faces leaving the electrode)
    I = 0.0
    for ax_ in range(3):
        for sgn in (1, -1):
            nb = np.roll(E_plus, sgn, axis=ax_) & inside & ~E_plus
            src = np.roll(nb, -sgn, axis=ax_)
            s1 = sig[src]; s2 = sig[nb]
            I += np.sum(2 * s1 * s2 / (s1 + s2) * args.res * 1e-3 * (V[src] - V[nb]))
    print(f"  solve {time.time()-t0:.0f} s, I(1 V) = {I*1e3:.3f} mA")
    gx, gy, gz = np.gradient(V, args.res * 1e-3)
    w = sig * (gx ** 2 + gy ** 2 + gz ** 2)              # W/m^3 at 1 V
    scale = (args.current_ma * 1e-3 / I)                 # volts per volt to reach the set current
    return w * scale ** 2 / (args.current_ma * 1e-3)     # sigma|E|^2 / I, per unit current


# ---------------- focal kernel (complex, 0.5 mm) ----------------
pos, _ = A.helmet_layout(axis, A.eeg_directions(args.m2m, tc, aff))
h = 0.5
# sample the field in the voxel frame on a cube; Rayleigh model is in shell-local coords = voxel orientation
ext = np.arange(-14, 14 + h, h)
Gc = np.stack(np.meshgrid(ext, ext, ext, indexing="ij"), -1).reshape(-1, 3)
along = Gc @ axis; across = np.linalg.norm(Gc - along[:, None] * axis, axis=1)
near = (np.abs(along) <= 14) & (across <= 8)
kern = np.zeros(len(Gc), complex)
t0 = time.time()
kern[near] = A.rayleigh_field(pos, A.EL_D_MM, np.zeros(3), Gc[near], sub=2)
kern = kern.reshape(len(ext), len(ext), len(ext))
kern *= args.p_brain * 1e6 / np.abs(kern).max()          # Pa, peak in brain
print(f"  focus kernel {time.time()-t0:.0f} s")

# ---------------- scan maps ----------------
K = args.k * 1e-2 / 1e6
half = A.TUMOR_D_MM / 2 + 10
fine = np.arange(-half, half + h, h)
P3 = np.stack(np.meshgrid(fine, fine, fine, indexing="ij")).reshape(3, -1)
coords = (tcR[:, None] + P3 / args.res)


def scan(wR):
    wf = ndimage.map_coordinates(wR, coords, order=1).reshape(len(fine), len(fine), len(fine))
    dV = (h * 1e-3) ** 3
    return K * fftconvolve(wf, kern[::-1, ::-1, ::-1], mode="same") * dV   # complex volts vs focus position


t0 = time.time()
base = scan(solve(sigma_map()))
rows = []
maps = {}
mid = len(fine) // 2
inside_tum = np.linalg.norm(np.stack(np.meshgrid(fine, fine, fine, indexing="ij")), axis=0) <= args.lesion_d / 2
for sL in args.sigmas:
    after = scan(solve(sigma_map(sL)))
    dV = np.abs(after - base)
    nd = args.noise * 1e-9
    peak = dV[inside_tum].max()
    t_snr3 = (3 * nd / peak) ** 2 / args.duty if peak > 0 else np.inf
    rows.append(dict(lesion_sigma=sL, tumour_sigma=A.SIGMA_TUMOR, lesion_d_mm=args.lesion_d, current_mA=args.current_ma,
                     p_brain_MPa=args.p_brain, baseline_max_nV=round(np.abs(base).max() * 1e9, 4),
                     change_max_nV=round(peak * 1e9, 4), change_mean_in_lesion_nV=round(dV[inside_tum].mean() * 1e9, 4),
                     seconds_per_spot_SNR3=round(t_snr3, 2)))
    maps[sL] = dV
    print(rows[-1])
A.write_csv(A.RES / "A06_ae_kill_check.csv", rows)

fig, axs = plt.subplots(1, 1 + len(args.sigmas), figsize=(4.2 * (1 + len(args.sigmas)), 4))
ext2 = [fine[0], fine[-1], fine[-1], fine[0]]
axs[0].imshow(np.abs(base[:, :, mid]) * 1e9, extent=ext2, cmap="viridis"); axs[0].set_title("before: |V_AE| (nV)")
for a, sL in zip(axs[1:], args.sigmas):
    im = a.imshow(maps[sL][:, :, mid] * 1e9, extent=ext2, cmap="magma")
    a.add_patch(plt.Circle((0, 0), args.lesion_d / 2, fill=False, ec="lime"))
    a.set_title(f"change after, lesion {sL} S/m (nV)"); plt.colorbar(im, ax=a, fraction=0.046)
for a in axs:
    a.add_patch(plt.Circle((0, 0), A.TUMOR_D_MM / 2, fill=False, ec="w", ls="--")); a.set_xlabel("mm")
fig.suptitle(f"A06 acoustoelectric kill check: {args.current_ma} mA, {args.p_brain} MPa in brain")
fig.tight_layout(); fig.savefig(A.FIG / "A06_ae_kill_check.png", dpi=140); plt.close(fig)
print(f"Done in {(time.time()-t0)/60:.1f} min")
