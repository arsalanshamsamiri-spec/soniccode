"""
SONIC-EEG Day 9: the first 3D run. Time-reversal focusing through ernie's real skull
in 3D, and the acoustoelectric signal V_AE computed from the 3D pressure field.

Why: Days 6-8 used 2D slices. A 2D slice is really an infinitely long "cylinder"
of skull, and 2D waves spread in one fewer direction, so 2D numbers can be off.
Day 7 also had to GUESS the focus shape out of the slice plane. In 3D both are real.

Setup (same as the Day 6 Oz run, z = 140, straight forward, 500 kHz):
  * A 3D box of ernie, 0.5 mm voxels: 70 mm along the beam x 62 x 62 mm across.
  * A square 2D matrix array, 32 x 32 elements, 1.5 mm pitch (48 x 48 mm),
    3 mm of water from the closest scalp (Day 6 used a 64-element line, 0.75 mm pitch).
  * Target 45 mm from the array, as in Day 6.
  * Three beams: water only (sets the 1 MPa reference), naive delays, and time reversal
    (a virtual source at the target, recorded by the array, played back reversed).

Then V_AE: the same voxel sum as Day 7, V_AE = K * sum_k P_k G(r_k).q_k, but with P_k read
from the 3D field (no out-of-plane guess).

Run:   ./run.sh 11_ernie_3d_focus.py m2m_ernie            (Oz, 500 kHz; ~15-25 min)
       ./run.sh 11_ernie_3d_focus.py m2m_ernie 140 25     (z level, angle)
Saves: focus3d/<run>_3d.npz (pressure fields, compressed), focus3d/<run>_3d.png,
       results/day9_3d.csv
"""
from pathlib import Path
import csv, sys, time, copy, importlib.util
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import ndimage

from kwave.kgrid import kWaveGrid
from kwave.kmedium import kWaveMedium
from kwave.ksource import kSource
from kwave.ksensor import kSensor
from kwave.kspaceFirstOrder3D import kspaceFirstOrder3DC
from kwave.options.simulation_options import SimulationOptions
from kwave.options.simulation_execution_options import SimulationExecutionOptions

# ================= SETTINGS =================
F0 = 500e3
Z_LEVEL, ANGLE = 140, 0.0
DX = 0.5e-3                     # 6 points per wavelength in water at 500 kHz (Day 6 used 0.3 mm in 2D)
NA, NL = 140, 124               # grid: along the beam x across; +2x10 PML = 160 x 144 (small prime factors = fast FFTs)
ARRAY_IDX = 8                   # array plane, voxels from the start of the box
N_EL, PITCH_MM = 32, 1.5        # 32 x 32 matrix array
GAP_MM = 3.0
TARGET_DEPTH_MM = 45.0
PML = 10
P_FREE_MPA = 1.0
# ===========================================
HERE = Path(__file__).resolve().parent
OUT = HERE / "focus3d"; OUT.mkdir(exist_ok=True)
RES = HERE / "results"; RES.mkdir(exist_ok=True)
_s = importlib.util.spec_from_file_location("day7", HERE / "08_acoustoelectric_signal.py")
d7 = importlib.util.module_from_spec(_s); _s.loader.exec_module(d7)
day6 = d7.day6
PROPS, BONE, BRAIN = day6.PROPS, day6.BONE, day6.BRAIN
SOFT = [1, 2, 3, 5, 6, 9, 10]


def cut_box(lab, z, ang_deg):
    """3D label box. Axis 0 = along the beam (u), axis 1 = lateral (v), axis 2 = out of plane (up)."""
    xs = np.nonzero(lab.any((1, 2)))[0]
    ys = np.nonzero((lab[:, :, z] > 0).any(0))[0]
    centre = np.array([(xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2, float(z)])
    a = np.deg2rad(ang_deg)
    u = np.array([-np.sin(a), np.cos(a), 0.0]); v = np.array([np.cos(a), np.sin(a), 0.0]); w = np.array([0, 0, 1.0])
    ax = (np.arange(NA) - ARRAY_IDX) * DX * 1e3
    lt = (np.arange(NL) - NL // 2) * DX * 1e3

    def sample(origin):
        A, L, W = np.meshgrid(ax, lt, lt, indexing="ij")
        P = origin[:, None, None, None] + u[:, None, None, None] * A + v[:, None, None, None] * L + w[:, None, None, None] * W
        return ndimage.map_coordinates(lab, P, order=0, mode="constant", cval=0)

    origin = centre - u * 150.0
    g = sample(origin)
    half = int(round(N_EL * PITCH_MM / 2 / (DX * 1e3)))
    ap = g[:, NL // 2 - half:NL // 2 + half, NL // 2 - half:NL // 2 + half] > 0
    first = np.argmax(ap, axis=0)[ap.any(0)].min()
    origin = origin + u * ((first - ARRAY_IDX) * DX * 1e3 - GAP_MM)
    return sample(origin)


def medium_from(g, water=False):
    if water:
        return kWaveMedium(sound_speed=1500, density=1000, alpha_coeff=0.0022, alpha_power=1.5)
    c = np.zeros(g.shape, np.float32); rho = np.zeros(g.shape, np.float32); al = np.zeros(g.shape, np.float32)
    for k, (ck, rk, ak) in PROPS.items():
        m = g == k
        c[m], rho[m], al[m] = ck, rk, ak
    return kWaveMedium(sound_speed=c, density=rho, alpha_coeff=al, alpha_power=1.5)


def run(kgrid, medium, mask, p_rows, record):
    """Classic compiled 3D k-Wave. Source rows / recorded rows follow MATLAB (column-major) order of mask."""
    src = kSource(); src.p_mask = mask; src.p = p_rows
    sens = kSensor(mask=np.ones(tuple(int(n) for n in kgrid.N), bool) if record == "p_max" else ARR, record=[record])
    so = SimulationOptions(pml_size=PML, pml_inside=False, save_to_disk=True, data_cast="single")
    eo = SimulationExecutionOptions(is_gpu_simulation=False, show_sim_log=False)
    kg, src, sens, med = (copy.deepcopy(o) for o in (kgrid, src, sens, medium))
    out = kspaceFirstOrder3DC(kg, src, sens, med, so, eo)
    v = np.asarray(out[record])
    if record == "p_max":
        return v.ravel().reshape(tuple(int(n) for n in kgrid.N), order="F")
    return v if v.shape[0] == ARR.sum() else v.T


lab = day6.load_ernie(sys.argv[1] if len(sys.argv) > 1 else "m2m_ernie")
if len(sys.argv) > 3:
    Z_LEVEL, ANGLE = int(sys.argv[2]), float(sys.argv[3])
name = f"ernie3d_f{int(F0/1e3):04d}kHz_z{Z_LEVEL}_ang{int(ANGLE):02d}"
t_start = time.time()
g = cut_box(lab, Z_LEVEL, ANGLE)

kgrid = kWaveGrid([NA, NL, NL], [DX, DX, DX])
dt = 0.3 * DX / 2800.0
Nt = int(np.ceil(2.0 * NA * DX / 1500.0 / dt))
kgrid.setTime(Nt, dt)
t = np.arange(Nt) * dt
ramp = np.clip(t / (3 / F0), 0, 1)

# matrix array on the plane ARRAY_IDX
idx = (NL // 2 + (np.arange(N_EL) - (N_EL - 1) / 2) * PITCH_MM / (DX * 1e3)).round().astype(int)
ARR = np.zeros((NA, NL, NL), bool)
ARR[ARRAY_IDX][np.ix_(idx, idx)] = True
el = np.array(np.unravel_index(np.flatnonzero(ARR.ravel(order="F")), ARR.shape, order="F")).T   # elements in F order
target = (ARRAY_IDX + int(round(TARGET_DEPTH_MM / (DX * 1e3))), NL // 2, NL // 2)
med = medium_from(g)
print(f"{name}: grid {NA}x{NL}x{NL} at {DX*1e3} mm, {Nt} steps, {len(el)} elements; target tissue label {g[target]}")

# geometric (naive) phases for a point focus in water
d = np.linalg.norm((el - np.array(target)) * DX, axis=1)
naive = 2 * np.pi * F0 * (d - d.max()) / 1500.0

# 1) time-reversal: virtual source at the target, recorded on the array
T1 = np.zeros((NA, NL, NL), bool); T1[target] = True
t0 = time.time()
rec = run(kgrid, med, T1, (ramp * np.sin(2 * np.pi * F0 * t))[None, :], "p")
win = t > t[-1] - 20 / F0
tr = -np.angle((rec[:, win] * np.exp(-1j * 2 * np.pi * F0 * t[win])[None, :]).sum(1))
print(f"  time-reversal recording done ({time.time()-t0:.0f} s)", flush=True)

beams = {}
for key, phases, m in [("water", naive, medium_from(g, True)), ("naive", naive, med), ("time_reversal", tr, med)]:
    t0 = time.time()
    beams[key] = run(kgrid, m, ARR, ramp[None, :] * np.sin(2 * np.pi * F0 * t[None, :] + phases[:, None]), "p_max")
    print(f"  {key} beam done ({time.time()-t0:.0f} s)", flush=True)

scale = P_FREE_MPA * 1e6 / beams["water"].max()
P = {k: v * scale for k, v in beams.items()}

# ---------------- metrics ----------------
brain = np.isin(g, BRAIN); soft = np.isin(g, SOFT)
rows = []
for key in ("water", "naive", "time_reversal"):
    p = P[key]
    inside = brain if key != "water" else np.ones_like(brain)
    pk = np.unravel_index(np.argmax(np.where(inside, p, 0)), p.shape)
    miss = np.linalg.norm((np.array(pk) - np.array(target)) * DX * 1e3)
    half = p >= 0.5 * p[pk]
    blob, _ = ndimage.label(half); blob = blob == blob[pk]
    widths = [(np.ptp(np.nonzero(blob)[i]) + 1) * DX * 1e3 for i in range(3)]
    rows.append(dict(run=name, method=key, dimension="3D",
                     pressure_at_target_MPa=round(p[target] / 1e6, 4),
                     pct_of_water=round(100 * p[target] / 1e6 / P_FREE_MPA, 1),
                     focus_miss_mm=round(miss, 2),
                     focal_length_mm=round(widths[0], 1), focal_width_lat_mm=round(widths[1], 1),
                     focal_width_up_mm=round(widths[2], 1),
                     focal_volume_mm3=round(blob.sum() * (DX * 1e3)**3, 1),
                     brain_max_MPa=round(p[brain].max() / 1e6, 4), soft_tissue_max_MPa=round(p[soft].max() / 1e6, 4)))
    print(f"  {key:<14} target {p[target]/1e6:.3f} MPa ({100*p[target]/1e6:.1f}% of water), miss {miss:.1f} mm, "
          f"-6 dB size {widths[0]:.1f} x {widths[1]:.1f} x {widths[2]:.1f} mm, scalp/soft max {p[soft].max()/1e6:.3f} MPa")

# ---------------- V_AE from the 3D field ----------------
tr_p = P["time_reversal"]
coords = np.array([target[0] + d7.B / (DX * 1e3), target[1] + d7.L / (DX * 1e3), target[2] - d7.O / (DX * 1e3)])   # Day 7's 'out' axis points down
Pk = ndimage.map_coordinates(tr_p, coords, order=1, mode="nearest")
V = d7.K * (d7.G @ (Pk * d7.q))
vae_oz = V[d7.OZ]
P_eff = (Pk * d7.w).sum()
# Day 7's 2D estimate for the same run, for comparison
d2 = None
f7 = RES / "day7_vae.csv"
if f7.exists():
    for r in csv.DictReader(open(f7)):
        if r["run"] == day6.run_name(F0, Z_LEVEL, ANGLE, False) and r["method"] == "time_reversal":
            d2 = r
for r in rows:
    if r["method"] == "time_reversal":
        r.update(vae_Oz_nV=round(vae_oz * 1e9, 4), pressure_over_patch_MPa=round(P_eff / 1e6, 4),
                 vae_Oz_nV_2D_day7=(d2["vae_Oz_nV"] if d2 else ""))
print(f"  V_AE at Oz from the 3D field: {vae_oz*1e9:.4f} nV"
      + (f"   (Day 7, 2D slice: {d2['vae_Oz_nV']} nV)" if d2 else ""))

new = not (RES / "day9_3d.csv").exists()
keys = list(rows[-1].keys())
with open(RES / "day9_3d.csv", "a", newline="") as fh:
    wr = csv.DictWriter(fh, fieldnames=keys)
    if new: wr.writeheader()
    for r in rows: wr.writerow({k: r.get(k, "") for k in keys})
np.savez_compressed(OUT / f"{name}_3d.npz", label=g.astype(np.uint8), target=np.array(target),
                    **{k: (v / 1e6).astype(np.float16) for k, v in P.items()})

# ---------------- picture ----------------
fig, axs = plt.subplots(2, 3, figsize=(15, 9))
ext_a = [(-NL // 2) * DX * 1e3, (NL // 2) * DX * 1e3, (NA - ARRAY_IDX) * DX * 1e3, -ARRAY_IDX * DX * 1e3]
for j, key in enumerate(("water", "naive", "time_reversal")):
    for i, (sl, lbl) in enumerate([(np.s_[:, :, target[2]], "beam / left-right"), (np.s_[:, target[1], :], "beam / up-down")]):
        a = axs[i, j]
        im = a.imshow(P[key][sl] / 1e6, extent=ext_a, cmap="inferno", vmin=0)
        a.contour(np.linspace(ext_a[0], ext_a[1], NL), np.linspace(ext_a[3], ext_a[2], NA),
                  np.isin(g[sl], BONE).astype(float), levels=[0.5], colors="cyan", linewidths=0.6)
        a.plot(0, (target[0] - ARRAY_IDX) * DX * 1e3, "g+", ms=10)
        a.set_title(f"{key} ({lbl})"); a.set_xlabel("mm"); a.set_ylabel("depth from array (mm)")
        plt.colorbar(im, ax=a, fraction=0.046, label="MPa")
fig.suptitle(f"Day 9, first 3D run: {name} | time reversal {rows[2]['pct_of_water']:.1f}% of water at target, "
             f"miss {rows[2]['focus_miss_mm']} mm | V_AE(Oz) {vae_oz*1e9:.3f} nV", y=1.01)
fig.tight_layout(); fig.savefig(OUT / f"{name}_3d.png", dpi=130, bbox_inches="tight"); plt.close(fig)
print(f"Done in {(time.time()-t_start)/60:.1f} min. Saved results/day9_3d.csv and focus3d/{name}_3d.*")
