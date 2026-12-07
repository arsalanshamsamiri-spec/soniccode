"""
SONIC-EEG Ablate A02: the full helmet's focus through ernie's real skull, in 3D.

Question: how much of the helmet's pressure survives the skull when the sound comes
from the whole crown (not one 48 mm patch), and does the focus stay on the tumour?

Why a box and not the whole helmet: the real helmet is 240 mm across, which at
0.6 mm voxels is far too big for a laptop. So we simulate a box around the tumour
(default 128 mm) and put the "helmet" on the box walls: every water voxel on the
walls that lies inside the helmet's cone (as seen from the tumour) is a source.
Sound from those walls reaches the tumour from the same directions as the real
helmet, so the skull loss (transmission T) is the same idea. The helmet's own
focal gain G comes from A01/Rayleigh, so:

        element pressure needed = 26 MPa / (T x G)

Three beams, as in Day 9: water (reference), naive delays, time reversal (TR).

Run:   python A02_full_helmet_3d.py m2m_ernie                 (default: 0.6 mm, 128 mm box, CPU)
       python A02_full_helmet_3d.py m2m_ernie --dx 0.5 --box 140 --gpu
Time:  roughly 1-3 h per beam on a 4-core laptop at the defaults; minutes on a GPU (Colab).
Saves: results/A02_full_helmet_3d.csv, results/A02_<run>.npz, figures/A02_<run>.png
"""
import time, copy, argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import ndimage

import ablate_common as A

ap = argparse.ArgumentParser()
ap.add_argument("m2m", nargs="?", default="m2m_ernie")
ap.add_argument("--dx", type=float, default=0.6, help="voxel size, mm")
ap.add_argument("--box", type=float, default=128.0, help="box edge, mm")
ap.add_argument("--axis", type=float, nargs=3, default=None, help="helmet axis (voxel frame); default = outward through the tumour")
ap.add_argument("--gpu", action="store_true")
ap.add_argument("--no-tumor", action="store_true", help="leave the tumour out (plain brain)")
args = ap.parse_args()

from kwave.kgrid import kWaveGrid
from kwave.ksource import kSource
from kwave.ksensor import kSensor
from kwave.kspaceFirstOrder3D import kspaceFirstOrder3DC
from kwave.options.simulation_options import SimulationOptions
from kwave.options.simulation_execution_options import SimulationExecutionOptions

DX = args.dx * 1e-3
N = int(round(args.box / args.dx)); N += N % 2
PML = 10
SRC_LAYER = 2

lab, aff = A.load_ernie(args.m2m)
tc = A.tumor_center(lab)
bc, hc = A.head_geometry(lab)
axis = A.nrm(args.axis) if args.axis else A.nrm(tc - hc)
labT = lab if args.no_tumor else A.add_tumor(lab, tc)
name = f"A02_dx{args.dx:.2f}_box{int(args.box)}" + ("_notumor" if args.no_tumor else "")
print(f"{name}: tumour at voxel {tc.round(1)}, helmet axis {axis.round(3)}, grid {N}^3")

# ---- labels in the box (axis-aligned with ernie's voxel axes, centred on the tumour) ----
off = (np.arange(N) - N / 2 + 0.5) * args.dx
G = np.stack(np.meshgrid(off, off, off, indexing="ij"))
coords = tc[:, None, None, None] + G
g = ndimage.map_coordinates(labT, coords.reshape(3, -1), order=0, mode="constant", cval=0).reshape(N, N, N)
tgt = (N // 2, N // 2, N // 2)

# ---- source = water voxels on the box walls inside the helmet cone ----
shell = np.zeros_like(g, bool)
s = SRC_LAYER
shell[s, :, :] = shell[-s - 1, :, :] = True
shell[:, s, :] = shell[:, -s - 1, :] = True
shell[:, :, s] = shell[:, :, -s - 1] = True
shell[:s] = shell[-s:] = False; shell[:, :s] = shell[:, -s:] = False; shell[:, :, :s] = shell[:, :, -s:] = False
d = G / np.maximum(np.linalg.norm(G, axis=0), 1e-9)
cone = np.tensordot(axis, d, axes=1) >= np.cos(np.deg2rad(A.SHELL_HALF_ANGLE))
SRC = shell & cone & (g == 0)
blocked = (shell & cone & (g != 0)).sum()
frac_blocked = blocked / max(1, (shell & cone).sum())
print(f"  source voxels {SRC.sum()}; {100*frac_blocked:.1f}% of the cone's wall is inside the head"
      + ("  -> make --box bigger" if frac_blocked > 0.05 else ""))

dt = 0.3 * DX / 2800.0
Nt = int(np.ceil(2.6 * N * DX / 1500.0 / dt))
t = np.arange(Nt) * dt
ramp = np.clip(t / (3 / A.F0), 0, 1)
kgrid = kWaveGrid([N, N, N], [DX, DX, DX]); kgrid.setTime(Nt, dt)


def run(medium, mask, rows, record, sensor_mask):
    src = kSource(); src.p_mask = mask; src.p = rows.astype(np.float32)
    sens = kSensor(mask=sensor_mask, record=[record])
    so = SimulationOptions(pml_size=PML, pml_inside=False, save_to_disk=True, data_cast="single")
    eo = SimulationExecutionOptions(is_gpu_simulation=args.gpu, show_sim_log=False)
    kg, src, sens, med = (copy.deepcopy(o) for o in (kgrid, src, sens, medium))
    out = np.asarray(kspaceFirstOrder3DC(kg, src, sens, med, so, eo)[record])
    if record == "p_max":
        return out.ravel().reshape((N, N, N), order="F")
    return out if out.shape[0] == sensor_mask.sum() else out.T


ALL = np.ones_like(g, bool)
med = A.kw_medium(g); medW = A.kw_medium(g, water=True)
el = A.mask_coords_in_order(SRC, "F")
dist = np.linalg.norm((el - np.array(tgt)) * DX, axis=1)
naive = 2 * np.pi * A.F0 * (dist - dist.max()) / 1500.0

t0 = time.time()
T1 = np.zeros_like(g, bool); T1[tgt] = True
rec = run(med, T1, (ramp * np.sin(2 * np.pi * A.F0 * t))[None, :], "p", SRC)
win = t > t[-1] - 20 / A.F0
tr = -np.angle((rec[:, win] * np.exp(-1j * 2 * np.pi * A.F0 * t[win])[None, :]).sum(1))
print(f"  TR recording {time.time()-t0:.0f} s", flush=True)

P = {}
for key, ph, m in (("water", naive, medW), ("naive", naive, med), ("time_reversal", tr, med)):
    t0 = time.time()
    P[key] = run(m, SRC, ramp[None, :] * np.sin(2 * np.pi * A.F0 * t[None, :] + ph[:, None]), "p_max", ALL)
    print(f"  {key} {time.time()-t0:.0f} s", flush=True)

ref = P["water"][tgt]
brain = np.isin(g, [1, 2, 20]); bone = np.isin(g, A.day6().BONE); scalp = np.isin(g, [5, 9, 10])

# helmet focal gain from the shell layout (water, Rayleigh), for the element pressure
eeg = A.eeg_directions(args.m2m, tc, aff)
pos = A.helmet_layout(axis, eeg)[0]
Gs = abs(A.rayleigh_field(pos, A.EL_D_MM, np.zeros(3), np.zeros((1, 3)))[0])

rows = []
for key in ("water", "naive", "time_reversal"):
    p = P[key] / ref
    inside = brain if key != "water" else ALL
    pk = np.unravel_index(np.argmax(np.where(inside, p, 0)), p.shape)
    miss = np.linalg.norm((np.array(pk) - np.array(tgt)) * args.dx)
    blob, _ = ndimage.label(p >= 0.5 * p[pk]); blob = blob == blob[pk]
    sizes = [(np.ptp(np.nonzero(blob)[i]) + 1) * args.dx for i in range(3)]
    away = inside & ~ndimage.binary_dilation(blob, iterations=int(5 / args.dx))
    T = p[tgt]
    rows.append(dict(run=name, method=key, transmission_T=round(T, 4), focus_miss_mm=round(miss, 2),
                     size_x_mm=round(sizes[0], 1), size_y_mm=round(sizes[1], 1), size_z_mm=round(sizes[2], 1),
                     worst_sidelobe_in_brain=round(p[away].max() / max(p[pk], 1e-12), 3) if away.any() else "",
                     scalp_max_rel=round(p[scalp].max(), 3) if scalp.any() else "",
                     skull_max_rel=round(p[bone].max(), 3) if bone.any() else "",
                     shell_gain_G=round(Gs, 1), n_elements=len(pos),
                     element_MPa_for_26=round(A.P_INTRINSIC_MPA / (max(T, 1e-6) * Gs), 3) if key != "water" else "",
                     element_MPa_for_nanodroplet=round(A.P_NANODROP_MPA / (max(T, 1e-6) * Gs), 3) if key != "water" else "",
                     source_wall_blocked_pct=round(100 * frac_blocked, 1)))
    print({k: rows[-1][k] for k in ("method", "transmission_T", "focus_miss_mm", "element_MPa_for_26")})

A.write_csv(A.RES / "A02_full_helmet_3d.csv", rows)
np.savez_compressed(A.RES / f"{name}.npz", label=g.astype(np.uint8), target=np.array(tgt), axis=axis,
                    **{k: (v / ref).astype(np.float16) for k, v in P.items()})

fig, axs = plt.subplots(2, 3, figsize=(15, 9))
ext = [off[0], off[-1], off[-1], off[0]]
for j, key in enumerate(("water", "naive", "time_reversal")):
    for i, sl in enumerate((np.s_[:, :, tgt[2]], np.s_[:, tgt[1], :])):
        a = axs[i, j]
        im = a.imshow(P[key][sl].T / ref, extent=ext, cmap="inferno", vmin=0, origin="upper")
        a.contour(off, off, np.isin(g[sl], A.day6().BONE).T.astype(float), levels=[0.5], colors="cyan", linewidths=0.5)
        a.contour(off, off, (g[sl] == 20).T.astype(float), levels=[0.5], colors="lime", linewidths=0.8)
        a.set_title(f"{key} ({'axial' if i == 0 else 'coronal'})"); a.set_xlabel("mm")
        plt.colorbar(im, ax=a, fraction=0.046, label="p / p_water(target)")
tr_row = rows[2]
fig.suptitle(f"A02 full helmet through ernie | TR transmission {tr_row['transmission_T']} | "
             f"element pressure for 26 MPa: {tr_row['element_MPa_for_26']} MPa ({len(pos)} elements)")
fig.tight_layout(); fig.savefig(A.FIG / f"{name}.png", dpi=130); plt.close(fig)
print("Saved results/A02_full_helmet_3d.csv and figures/" + name + ".png")
