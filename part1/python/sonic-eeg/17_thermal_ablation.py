"""
SONIC-EEG Day 17: can the helmet COOK a tumour (thermal ablation) before it cooks the skull?

This is how the FDA-approved brain ultrasound treatment works (Exablate, for tremor): ~10-20 s of
continuous ultrasound heats a few mm of tissue to ~55 C. Tissue dies once the thermal dose
reaches 240 "cumulative equivalent minutes at 43 C" (CEM43, Sapareto & Dewey 1984).

Input: the Day 9 3D field (focus3d/ernie3d_f0500kHz_z140_ang00_3d.npz), time reversal, 500 kHz,
pressure per 1 MPa of drive (water-equivalent source pressure).
Heat source: q = 2 alpha I = alpha p^2 / (rho c)   (alpha in Np/m from the Day 6 table, alpha_power 1.5)
Temperature: Pennes bioheat equation, 3D, 0.5 mm grid, explicit time steps:
    rho c_p dT/dt = div(k grad T) - w rho_b c_b (T - 37) + q
Linear in q, so one run at drive 1 gives every drive: T = T_base + D^2 * rise.
The coupling water is held at a fixed temperature (37 C, or chilled like Exablate's ~15 C).

ASSUMPTIONS (say on the poster): k-wave's bone "absorption" also includes scattering, so skull
heating is probably over-estimated a little; thermal properties are textbook (IT'IS database
style round numbers); CW sonication; no change of absorption with temperature.

Run:   python 17_thermal_ablation.py            (about 3-6 min on a laptop)
Saves: results/day17_thermal.csv, results/day17_thermal.png
"""
from pathlib import Path
import csv, time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ================= SETTINGS =================
F_MHZ = 0.5
DX = 0.5e-3
DT = 0.05                      # s (stable below ~0.29 s)
T_ON, T_OFF = 20.0, 20.0       # s of sonication, then s of cooling while dose still adds up
DRIVES = [1, 2, 3, 4, 5, 6, 7, 8, 10, 12]
WATER_TEMPS = [37.0, 15.0]
PRECOOL_S = 300.0              # chill the scalp before treating (Exablate does this)
# label: (alpha dB/(MHz^1.5 cm) from Day 6, rho, c, k W/m/K, cp J/kg/K, perfusion 1/s)
TISSUE = {
    0: (0.0022, 1000, 1500, 0.60, 4180, 0.0),       # coupling water (held fixed)
    1: (0.6, 1046, 1546, 0.48, 3583, 0.004),       # white matter
    2: (0.6, 1046, 1546, 0.55, 3696, 0.009),       # gray matter
    3: (0.0022, 1007, 1504, 0.57, 4096, 0.0),      # CSF
    5: (0.8, 1090, 1610, 0.37, 3391, 0.002),       # scalp
    7: (8.0, 1850, 2800, 0.32, 1313, 0.0005),      # compact bone
    8: (8.0, 1700, 2300, 0.31, 2274, 0.003),       # spongy bone
    9: (0.2, 1050, 1578, 0.52, 3617, 0.05),        # blood (sinus: fast flow, strong cooling)
    10: (0.8, 1090, 1588, 0.49, 3421, 0.0007),     # muscle
}
RHO_C_BLOOD = 1050 * 3617
# ===========================================
HERE = Path(__file__).resolve().parent
RES = HERE / "results"; RES.mkdir(exist_ok=True)
d = np.load(HERE / "focus3d" / "ernie3d_f0500kHz_z140_ang00_3d.npz")
lab, tgt = d["label"].astype(int), tuple(d["target"])
p1 = d["time_reversal"].astype(np.float64) * 1e6          # Pa at drive 1
shape = lab.shape

def prop(i):
    a = np.zeros(shape)
    for L, v in TISSUE.items(): a[lab == L] = v[i]
    return a
alpha = prop(0) * F_MHZ ** 1.5 * 100 / 8.686               # Np/m
rho, c, k, cp, w = prop(1), prop(2), prop(3), prop(4), prop(5)
q1 = alpha * p1 ** 2 / (rho * c)                            # W/m^3 at drive 1
rc = rho * cp
WATER = lab == 0
BONE = np.isin(lab, [7, 8]); SCALP = np.isin(lab, [5, 10]); BRAIN = np.isin(lab, [1, 2, 3])
ii = np.indices(shape)
r_mm = np.sqrt(sum((ii[n] - tgt[n]) ** 2 for n in range(3))) * DX * 1e3

# harmonic-mean conductivity on faces
def face_k(ax):
    a = np.moveaxis(k, ax, 0)
    f = 2 * a[1:] * a[:-1] / (a[1:] + a[:-1] + 1e-12)
    return f
KF = [face_k(ax) for ax in range(3)]

def step(T, q, fixed_val):
    div = np.zeros(shape)
    for ax in range(3):
        Tm = np.moveaxis(T, ax, 0)
        flux = KF[ax] * (Tm[1:] - Tm[:-1]) / DX ** 2
        dv = np.moveaxis(div, ax, 0)
        dv[:-1] += flux; dv[1:] -= flux
    T = T + DT * (div - w * RHO_C_BLOOD * (T - 37.0) + q) / rc
    T[WATER] = fixed_val
    # box faces: body temperature (or water)
    for ax in range(3):
        for s in (0, -1):
            sl = [slice(None)] * 3; sl[ax] = s
            T[tuple(sl)] = np.where(WATER[tuple(sl)], fixed_val, 37.0)
    return T

def cem_rate(T):
    return np.where(T >= 43, 0.5 ** (43 - T), 0.25 ** (43 - T)) * DT / 60.0

print(f"Peak heating at drive 1: brain {q1[BRAIN].max()/1e6:.3f} W/cm^3-ish(MW/m^3), "
      f"bone {q1[BONE].max()/1e6:.3f} MW/m^3, scalp {q1[SCALP].max()/1e6:.3f} MW/m^3")

rows = []
store = {}
for Tw in WATER_TEMPS:
    t0 = time.time()
    # baseline (pre-cooled) temperature
    base = np.full(shape, 37.0); base[WATER] = Tw
    if Tw != 37.0:
        for _ in range(int(PRECOOL_S / DT)): base = step(base, 0.0, Tw)
    # rise per unit drive^2 (zero water temperature offset: superposition)
    rise = np.zeros(shape)
    D = np.array(DRIVES, float)[:, None, None, None]
    cem = np.zeros((len(DRIVES),) + shape, np.float32)
    tmax = np.zeros((len(DRIVES),) + shape, np.float32)
    nsteps = int((T_ON + T_OFF) / DT)
    trace_focus, trace_skull = [], []
    for n in range(nsteps):
        q = q1 if n * DT < T_ON else 0.0
        # superposition: rise obeys the same equation with 37 -> 0 offset and water held at 0
        div = np.zeros(shape)
        for ax in range(3):
            Tm = np.moveaxis(rise, ax, 0)
            flux = KF[ax] * (Tm[1:] - Tm[:-1]) / DX ** 2
            dv = np.moveaxis(div, ax, 0)
            dv[:-1] += flux; dv[1:] -= flux
        rise = rise + DT * (div - w * RHO_C_BLOOD * rise + q) / rc
        rise[WATER] = 0.0
        for ax in range(3):
            for s in (0, -1):
                sl = [slice(None)] * 3; sl[ax] = s; rise[tuple(sl)] = 0.0
        if n % 2 == 0:   # dose every 2 steps (0.1 s) to save time
            Tall = base[None] + D ** 2 * rise[None]
            cem += (cem_rate(Tall) * 2).astype(np.float32)
            np.maximum(tmax, Tall, out=tmax)
        trace_focus.append(rise[BRAIN & (r_mm < 3)].max()); trace_skull.append(rise[BONE].max())
    print(f"  water {Tw:.0f} C done in {time.time()-t0:.0f} s; at drive 1: focus +{max(trace_focus):.2f} C, "
          f"skull +{max(trace_skull):.2f} C")
    store[Tw] = (base, rise, cem, tmax, np.array(trace_focus), np.array(trace_skull))
    for j, Dv in enumerate(DRIVES):
        kill = cem[j] >= 240
        kill_brain_near = (kill & BRAIN & (r_mm <= 10)).sum() * (DX * 1e3) ** 3
        kill_brain_far = (kill & BRAIN & (r_mm > 10)).sum() * (DX * 1e3) ** 3
        kill_scalp = (kill & SCALP).sum() * (DX * 1e3) ** 3
        rows.append(dict(water_C=Tw, drive_MPa=Dv, focus_pressure_MPa=round(0.358 * Dv, 2),
                         focus_Tmax_C=round(float(tmax[j][BRAIN & (r_mm < 3)].max()), 1),
                         brain_Tmax_C=round(float(tmax[j][BRAIN].max()), 1),
                         skull_Tmax_C=round(float(tmax[j][BONE].max()), 1),
                         scalp_Tmax_C=round(float(tmax[j][SCALP].max()), 1),
                         lesion_at_target_mm3=round(kill_brain_near, 1),
                         brain_killed_elsewhere_mm3=round(kill_brain_far, 1),
                         scalp_killed_mm3=round(kill_scalp, 1)))
        r = rows[-1]
        print(f"    drive {Dv:>2} MPa ({r['focus_pressure_MPa']} MPa at focus): focus {r['focus_Tmax_C']} C, "
              f"skull {r['skull_Tmax_C']} C, scalp {r['scalp_Tmax_C']} C | lesion {r['lesion_at_target_mm3']} mm3, "
              f"brain killed elsewhere {r['brain_killed_elsewhere_mm3']} mm3, scalp killed {r['scalp_killed_mm3']} mm3")

with open(RES / "day17_thermal.csv", "w", newline="") as fh:
    wr = csv.DictWriter(fh, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)

# ---------------- figure ----------------
fig, axs = plt.subplots(1, 3, figsize=(18, 5.4))
a = axs[0]
for Tw, ls in zip(WATER_TEMPS, ("-", "--")):
    m = [r for r in rows if r["water_C"] == Tw]
    x = [r["drive_MPa"] for r in m]
    a.plot(x, [r["focus_Tmax_C"] for r in m], c="#d62828", ls=ls, lw=2, label=f"tumour focus (water {Tw:.0f} C)")
    a.plot(x, [r["skull_Tmax_C"] for r in m], c="#457b9d", ls=ls, lw=2, label=f"skull (water {Tw:.0f} C)")
    a.plot(x, [r["scalp_Tmax_C"] for r in m], c="#e9c46a", ls=ls, lw=2, label=f"scalp (water {Tw:.0f} C)")
a.axhline(55, c="k", lw=0.8, ls=":"); a.text(x[0], 56, "~55 C: clinical ablation target", fontsize=8)
a.set_xlabel("drive (MPa, water-equivalent source)"); a.set_ylabel("peak temperature (C)")
a.set_title(f"{T_ON:.0f} s continuous sonication: who heats first?"); a.legend(fontsize=7)
a = axs[1]
for Tw, ls in zip(WATER_TEMPS, ("-", "--")):
    m = [r for r in rows if r["water_C"] == Tw]
    x = [r["drive_MPa"] for r in m]
    a.semilogy(x, [max(r["lesion_at_target_mm3"], 0.1) for r in m], c="#d62828", ls=ls, lw=2, label=f"tumour killed (water {Tw:.0f} C)")
    a.semilogy(x, [max(r["scalp_killed_mm3"] + r["brain_killed_elsewhere_mm3"], 0.1) for r in m], c="#6c757d", ls=ls, lw=2,
               label=f"healthy tissue killed (water {Tw:.0f} C)")
a.set_xlabel("drive (MPa)"); a.set_ylabel("volume with CEM43 >= 240 (mm^3)"); a.legend(fontsize=7)
a.set_title("Lethal thermal dose: target vs collateral")
# temperature map at the drive where the lesion first appears (chilled water)
Tw = WATER_TEMPS[-1]; base, rise, cem, tmax, _, _ = store[Tw]
m = [r for r in rows if r["water_C"] == Tw]
j = next((i for i, r in enumerate(m) if r["lesion_at_target_mm3"] > 0), len(DRIVES) - 1)
a = axs[2]
sl = np.s_[:, tgt[1], :]
ext = [-shape[2] / 2 * DX * 1e3, shape[2] / 2 * DX * 1e3, shape[0] * DX * 1e3, 0]
im = a.imshow(tmax[j][sl], cmap="inferno", vmin=Tw, vmax=max(60, float(tmax[j][sl].max())), extent=ext)
a.contour(np.linspace(ext[0], ext[1], shape[2]), np.linspace(0, ext[2], shape[0]), BONE[sl].astype(float), levels=[0.5], colors="cyan", linewidths=0.6)
a.contour(np.linspace(ext[0], ext[1], shape[2]), np.linspace(0, ext[2], shape[0]), (cem[j][sl] >= 240).astype(float), levels=[0.5], colors="lime", linewidths=1.2)
plt.colorbar(im, ax=a, label="peak temperature (C)")
a.set_title(f"Drive {DRIVES[j]} MPa, water {Tw:.0f} C: peak temperature\n(lime = lethal dose, cyan = skull)")
a.set_xlabel("mm"); a.set_ylabel("depth from array (mm)")
fig.tight_layout(); fig.savefig(RES / "day17_thermal.png", dpi=130); plt.close(fig)
print("Saved results/day17_thermal.csv and .png")
