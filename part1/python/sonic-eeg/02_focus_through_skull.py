"""
SONIC-EEG starter 2: focus ultrasound through a skull, two ways.

What it does (2D, 500 kHz, layered head: water / scalp / skull / brain):
  A) "Naive" focusing: delays computed as if the head were all water.
  B) Time-reversal focusing: put a virtual source at the target, record what
     arrives at each array element, then fire each element with the matching
     phase. This automatically corrects for the skull.
Then it compares the two beams: where the focus lands, how big it is, and
how much pressure reaches the target.

Run:  python 02_focus_through_skull.py      (about 10 minutes on a laptop: it runs 4 simulations)
Outputs (in the "focus_maps" folder next to this script):
  - one picture per run, named by its settings, e.g.
      f0500kHz_skull07.0mm_bumpy_depth045mm.png
  - focus_results.csv: one row per method per run (every run is added, so
    all your experiments end up in one table you can chart in Excel/Sheets)

Things to try after it works (put the results in your lab notebook):
  - change SKULL_THICKNESS_MM (3 to 9 mm)
  - change F0 (250e3 to 1e6 Hz)
  - change TARGET_DEPTH_MM
  - make the skull bumpy (uneven thickness), which is where time reversal really wins
"""
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from kwave.kgrid import kWaveGrid
from kwave.kmedium import kWaveMedium
from kwave.ksource import kSource
from kwave.ksensor import kSensor
from kwave.kspaceFirstOrder import kspaceFirstOrder

# ---------------- settings you can change ----------------
F0 = 500e3                 # ultrasound frequency [Hz]
DX = 0.3e-3                # grid spacing [m] (smaller = more accurate but slower)
NX, NY = 256, 256          # grid size (depth x width) -> about 77 mm x 77 mm
N_ELEMENTS = 64            # array elements
PITCH_MM = 0.75            # element spacing [mm]
SCALP_MM = 4.0
SKULL_THICKNESS_MM = 7.0
TARGET_DEPTH_MM = 45.0     # depth of the target below the array
BUMPY_SKULL = True         # uneven skull thickness (more realistic)
BACKEND = "python"         # "python" works everywhere; "cpp" is faster if the compiled k-Wave binary runs on your computer
# ---------------------------------------------------------

# Tissue properties: sound speed [m/s], density [kg/m^3], absorption [dB/(MHz^y cm)]
TISSUE = {
    "water": (1500, 1000, 0.0022),
    "scalp": (1610, 1090, 0.8),
    "skull": (2800, 1850, 8.0),
    "brain": (1546, 1046, 0.6),
}

kgrid = kWaveGrid([NX, NY], [DX, DX])
x_mm = (np.arange(NX)) * DX * 1e3          # depth axis
y_mm = (np.arange(NY) - NY // 2) * DX * 1e3  # lateral axis

# ---- build the layered head ----
array_row = 10                          # array sits 10 grid points below the top
label = np.zeros((NX, NY), dtype=int)   # 0 water, 1 scalp, 2 skull, 3 brain
top_of_scalp = array_row * DX * 1e3 + 3.0   # 3 mm water gap under the array
Y = np.tile(y_mm, (NX, 1))
X = np.tile(x_mm[:, None], (1, NY))
skull_t = SKULL_THICKNESS_MM + (1.5 * np.sin(2 * np.pi * Y / 18.0) if BUMPY_SKULL else 0.0)
scalp_end = top_of_scalp + SCALP_MM
skull_end = scalp_end + skull_t
label[(X >= top_of_scalp) & (X < scalp_end)] = 1
label[(X >= scalp_end) & (X < skull_end)] = 2
label[X >= skull_end] = 3

names = ["water", "scalp", "skull", "brain"]
c = np.zeros((NX, NY)); rho = np.zeros((NX, NY)); alpha = np.zeros((NX, NY))
for i, n in enumerate(names):
    c[label == i], rho[label == i], alpha[label == i] = TISSUE[n]

medium = kWaveMedium(sound_speed=c, density=rho, alpha_coeff=alpha, alpha_power=1.5)

# ---- time settings: long enough to reach steady state ----
c_max = c.max()
dt = 0.3 * DX / c_max
t_end = 2.0 * (NX * DX) / 1500.0
Nt = int(np.ceil(t_end / dt))
kgrid.setTime(Nt, dt)
t = np.arange(Nt) * dt

# ---- array element positions (one row, centred) ----
elem_cols = (NY // 2 + (np.arange(N_ELEMENTS) - (N_ELEMENTS - 1) / 2)
             * PITCH_MM / (DX * 1e3)).round().astype(int)
array_mask = np.zeros((NX, NY), dtype=bool)
array_mask[array_row, elem_cols] = True
# k-wave-python orders mask points row by row, so for one row the order is
# simply left to right (elem_cols is already increasing).

target_row = array_row + int(round(TARGET_DEPTH_MM / (DX * 1e3)))
target_col = NY // 2
target_mm = (x_mm[target_row], y_mm[target_col])

ramp = np.clip(t / (3 / F0), 0, 1)      # smooth 3-cycle start


def cw_drive(phases):
    """Continuous wave for each element with the given phase (radians)."""
    return ramp[None, :] * np.sin(2 * np.pi * F0 * t[None, :] + phases[:, None])


def run_beam(phases):
    source = kSource()
    source.p_mask = array_mask
    source.p = cw_drive(phases)
    sensor = kSensor(mask=np.ones((NX, NY), dtype=bool), record=["p_max"])
    out = kspaceFirstOrder(kgrid, medium, source, sensor, pml_size=20, quiet=True, backend=BACKEND)
    return np.asarray(out["p_max"]).reshape((NX, NY))  # k-wave-python returns full-grid fields flattened in C (row) order


# ---- A) naive delays (assume everything is water) ----
elem_y_mm = y_mm[elem_cols]
elem_x_mm = x_mm[array_row]
dist = np.hypot(target_mm[0] - elem_x_mm, target_mm[1] - elem_y_mm) * 1e-3
naive_phase = 2 * np.pi * F0 * (dist - dist.max()) / 1500.0  # nearer elements fire later

# ---- B) time reversal: virtual source at the target, record at the array ----
src = kSource()
tr_mask = np.zeros((NX, NY), dtype=bool); tr_mask[target_row, target_col] = True
src.p_mask = tr_mask
src.p = (ramp * np.sin(2 * np.pi * F0 * t))[None, :]
sens = kSensor(mask=array_mask, record=["p"])
rec = np.asarray(kspaceFirstOrder(kgrid, medium, src, sens, pml_size=20, quiet=True, backend=BACKEND)["p"])
if rec.shape[0] != N_ELEMENTS:
    rec = rec.T
# phase of the received wave at F0, using the last ~20 cycles (steady state)
win = t > t[-1] - 20 / F0
ref = np.exp(-1j * 2 * np.pi * F0 * t[win])
received_phase = np.angle((rec[:, win] * ref[None, :]).sum(axis=1))  # in mask order
tr_phase = -received_phase   # phase conjugation = time reversal at one frequency

pA = run_beam(naive_phase)
pB = run_beam(tr_phase)

# ---- also a water-only reference with naive delays (the ideal) ----
medium_water = kWaveMedium(sound_speed=1500, density=1000, alpha_coeff=0.0022, alpha_power=1.5)
_med = medium; medium = medium_water
pW = run_beam(naive_phase)
medium = _med


def focus_stats(p):
    brain = label == 3
    pb = np.where(brain, p, 0)
    i, j = np.unravel_index(np.argmax(pb), pb.shape)
    shift = np.hypot(x_mm[i] - target_mm[0], y_mm[j] - target_mm[1])
    half = pb >= 0.5 * pb[i, j]
    area = half.sum() * (DX * 1e3) ** 2
    return pb[i, j], p[target_row, target_col], shift, area, (x_mm[i], y_mm[j])


# ---- output folder + file names built from the settings (zero-padded so they sort) ----
OUT_DIR = Path(__file__).resolve().parent / "focus_maps"
OUT_DIR.mkdir(exist_ok=True)
run_name = (f"f{F0/1e3:04.0f}kHz_skull{SKULL_THICKNESS_MM:04.1f}mm_"
            f"{'bumpy' if BUMPY_SKULL else 'flat'}_depth{TARGET_DEPTH_MM:03.0f}mm")
csv_path = OUT_DIR / "focus_results.csv"

print(f"Target at depth {target_mm[0]:.1f} mm, skull {SKULL_THICKNESS_MM} mm, {F0/1e3:.0f} kHz")
sW = focus_stats(pW)
rows = []
for name, p in [("Water only (ideal)", pW), ("A) naive delays", pA), ("B) time reversal", pB)]:
    pk, at_t, shift, area, loc = focus_stats(p)
    print(f"{name:20s} peak={pk/sW[0]*100:6.1f}% of water | at target={at_t/sW[1]*100:6.1f}% "
          f"| focus shift={shift:5.2f} mm | -6 dB focal area={area:6.1f} mm^2")
    rows.append({
        "run": run_name, "frequency_kHz": F0 / 1e3, "skull_thickness_mm": SKULL_THICKNESS_MM,
        "skull_shape": "bumpy" if BUMPY_SKULL else "flat", "target_depth_mm": TARGET_DEPTH_MM,
        "method": name, "peak_pct_of_water": round(pk / sW[0] * 100, 2),
        "pressure_at_target_pct_of_water": round(at_t / sW[1] * 100, 2),
        "focus_shift_mm": round(shift, 2), "focal_area_mm2": round(area, 1),
    })

# add this run's rows to the results table (creates it with a header the first time)
new_file = not csv_path.exists()
with open(csv_path, "a", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    if new_file:
        w.writeheader()
    w.writerows(rows)
print(f"Added results to {csv_path}")

fig, axs = plt.subplots(1, 3, figsize=(13, 4.5))
vmax = pW.max()
for ax, p, title in zip(axs, [pW, pA, pB], ["Water only (ideal)", "A) Naive delays through skull", "B) Time reversal through skull"]):
    im = ax.imshow(p / vmax, extent=[y_mm[0], y_mm[-1], x_mm[-1], x_mm[0]], cmap="inferno", vmin=0, vmax=1 if p is pW else 0.6)
    if p is not pW:
        ax.contour(y_mm, x_mm, label, levels=[0.5, 1.5, 2.5], colors="cyan", linewidths=0.6)
    ax.plot(target_mm[1], target_mm[0], "c+", ms=12)
    ax.set_title(title); ax.set_xlabel("lateral (mm)"); ax.set_ylabel("depth (mm)")
    plt.colorbar(im, ax=ax, fraction=0.046, label="pressure / water peak")
fig.suptitle(f"{F0/1e3:.0f} kHz | skull {SKULL_THICKNESS_MM} mm "
             f"({'bumpy' if BUMPY_SKULL else 'flat'}) | target {TARGET_DEPTH_MM:.0f} mm deep", y=1.02)
fig.tight_layout()
out_png = OUT_DIR / f"{run_name}.png"
fig.savefig(out_png, dpi=150, bbox_inches="tight")
print(f"Saved {out_png}")
