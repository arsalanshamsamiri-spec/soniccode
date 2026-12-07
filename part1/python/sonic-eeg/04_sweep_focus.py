"""
SONIC-EEG: run the Day 4 (Saturday) skull-focusing experiments automatically.

Uses exactly the same physics as 02_focus_through_skull.py, wrapped in a
function so it can be run for many settings in one go:
  skull thickness  x  skull shape (bumpy / flat)  x  frequency  x  target depth
Saves:
  focus_maps/<run name>.png         3-panel picture per run (same names as script 02)
  results/day4_sweep.csv            every number from every run

Run:  python 04_sweep_focus.py
"""
from pathlib import Path
import csv, sys, time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import ndimage

from kwave.kgrid import kWaveGrid
from kwave.kmedium import kWaveMedium
from kwave.ksource import kSource
from kwave.ksensor import kSensor
from kwave.kspaceFirstOrder import kspaceFirstOrder

BACKEND = "python"         # "python" works everywhere; the "cpp" binary records different outputs
DX = 0.3e-3
NX, NY = 256, 256
N_ELEMENTS = 64
PITCH_MM = 0.75
SCALP_MM = 4.0

# (frequency Hz, skull thickness mm, bumpy?, target depth mm)
DEFAULT = (500e3, 7.0, True, 45.0)
RUNS = []
for th in [3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]:
    for bumpy in [True, False]:
        RUNS.append((500e3, th, bumpy, 45.0))
for f in [250e3, 375e3, 625e3, 750e3, 1000e3]:
    for bumpy in [True, False]:
        RUNS.append((f, 7.0, bumpy, 45.0))
for d in [30.0, 37.5, 52.5, 60.0]:
    for bumpy in [True, False]:
        RUNS.append((500e3, 7.0, bumpy, d))

TISSUE = {
    "water": (1500, 1000, 0.0022),
    "scalp": (1610, 1090, 0.8),
    "skull": (2800, 1850, 8.0),
    "brain": (1546, 1046, 0.6),
}

HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "focus_maps"; OUT_DIR.mkdir(exist_ok=True)
RES_DIR = HERE / "results"; RES_DIR.mkdir(exist_ok=True)


def simulate(F0, SKULL_THICKNESS_MM, BUMPY_SKULL, TARGET_DEPTH_MM):
    kgrid = kWaveGrid([NX, NY], [DX, DX])
    x_mm = np.arange(NX) * DX * 1e3
    y_mm = (np.arange(NY) - NY // 2) * DX * 1e3
    array_row = 10
    label = np.zeros((NX, NY), dtype=int)
    top_of_scalp = array_row * DX * 1e3 + 3.0
    Y = np.tile(y_mm, (NX, 1)); X = np.tile(x_mm[:, None], (1, NY))
    skull_t = SKULL_THICKNESS_MM + (1.5 * np.sin(2 * np.pi * Y / 18.0) if BUMPY_SKULL else 0.0)
    scalp_end = top_of_scalp + SCALP_MM
    skull_end = scalp_end + skull_t
    label[(X >= top_of_scalp) & (X < scalp_end)] = 1
    label[(X >= scalp_end) & (X < skull_end)] = 2
    label[X >= skull_end] = 3
    c = np.zeros((NX, NY)); rho = np.zeros((NX, NY)); alpha = np.zeros((NX, NY))
    for i, n in enumerate(["water", "scalp", "skull", "brain"]):
        c[label == i], rho[label == i], alpha[label == i] = TISSUE[n]
    medium = kWaveMedium(sound_speed=c, density=rho, alpha_coeff=alpha, alpha_power=1.5)

    dt = 0.3 * DX / c.max()
    Nt = int(np.ceil(2.0 * (NX * DX) / 1500.0 / dt))
    kgrid.setTime(Nt, dt)
    t = np.arange(Nt) * dt

    elem_cols = (NY // 2 + (np.arange(N_ELEMENTS) - (N_ELEMENTS - 1) / 2)
                 * PITCH_MM / (DX * 1e3)).round().astype(int)
    array_mask = np.zeros((NX, NY), dtype=bool); array_mask[array_row, elem_cols] = True
    target_row = array_row + int(round(TARGET_DEPTH_MM / (DX * 1e3)))
    target_col = NY // 2
    target_mm = (x_mm[target_row], y_mm[target_col])
    ramp = np.clip(t / (3 / F0), 0, 1)

    def run_beam(phases, med):
        source = kSource(); source.p_mask = array_mask
        source.p = ramp[None, :] * np.sin(2 * np.pi * F0 * t[None, :] + phases[:, None])
        sensor = kSensor(mask=np.ones((NX, NY), dtype=bool), record=["p_max"])
        out = kspaceFirstOrder(kgrid, med, source, sensor, pml_size=20, quiet=True, backend=BACKEND)
        return np.asarray(out["p_max"]).reshape((NX, NY))

    elem_y_mm = y_mm[elem_cols]; elem_x_mm = x_mm[array_row]
    dist = np.hypot(target_mm[0] - elem_x_mm, target_mm[1] - elem_y_mm) * 1e-3
    naive_phase = 2 * np.pi * F0 * (dist - dist.max()) / 1500.0

    src = kSource()
    tr_mask = np.zeros((NX, NY), dtype=bool); tr_mask[target_row, target_col] = True
    src.p_mask = tr_mask
    src.p = (ramp * np.sin(2 * np.pi * F0 * t))[None, :]
    sens = kSensor(mask=array_mask, record=["p"])
    rec = np.asarray(kspaceFirstOrder(kgrid, medium, src, sens, pml_size=20, quiet=True, backend=BACKEND)["p"])
    if rec.shape[0] != N_ELEMENTS:
        rec = rec.T
    win = t > t[-1] - 20 / F0
    ref = np.exp(-1j * 2 * np.pi * F0 * t[win])
    tr_phase = -np.angle((rec[:, win] * ref[None, :]).sum(axis=1))

    pA = run_beam(naive_phase, medium)
    pB = run_beam(tr_phase, medium)
    pW = run_beam(naive_phase, kWaveMedium(sound_speed=1500, density=1000, alpha_coeff=0.0022, alpha_power=1.5))
    return dict(pW=pW, pA=pA, pB=pB, label=label, x_mm=x_mm, y_mm=y_mm,
                target=(target_row, target_col), target_mm=target_mm)


def focus_stats(p, s):
    x_mm, y_mm, label = s["x_mm"], s["y_mm"], s["label"]
    tr, tc = s["target"]
    pb = np.where(label == 3, p, 0)
    i, j = np.unravel_index(np.argmax(pb), pb.shape)
    shift = np.hypot(x_mm[i] - s["target_mm"][0], y_mm[j] - s["target_mm"][1])
    half = pb >= 0.5 * pb[i, j]
    area_all = half.sum() * (DX * 1e3) ** 2
    # improved focal area: only the connected blob that contains the peak
    lab, _ = ndimage.label(half)
    blob = lab == lab[i, j]
    area_main = blob.sum() * (DX * 1e3) ** 2
    rows_b, cols_b = np.nonzero(blob)
    length = (rows_b.max() - rows_b.min() + 1) * DX * 1e3
    width = (cols_b.max() - cols_b.min() + 1) * DX * 1e3
    return dict(peak=pb[i, j], at_target=p[tr, tc], shift=shift, area_all=area_all,
                area_main=area_main, length=length, width=width)


def run_name(F0, th, bumpy, d):
    return f"f{F0/1e3:04.0f}kHz_skull{th:04.1f}mm_{'bumpy' if bumpy else 'flat'}_depth{d:03.0f}mm"


def save_picture(s, F0, th, bumpy, d, name):
    pW, pA, pB = s["pW"], s["pA"], s["pB"]
    x_mm, y_mm = s["x_mm"], s["y_mm"]
    fig, axs = plt.subplots(1, 3, figsize=(13, 4.5))
    vmax = pW.max()
    for ax, p, title in zip(axs, [pW, pA, pB], ["Water only (ideal)", "A) Naive delays through skull",
                                                  "B) Time reversal through skull"]):
        im = ax.imshow(p / vmax, extent=[y_mm[0], y_mm[-1], x_mm[-1], x_mm[0]], cmap="inferno",
                       vmin=0, vmax=1 if p is pW else 0.6)
        if p is not pW:
            ax.contour(y_mm, x_mm, s["label"], levels=[0.5, 1.5, 2.5], colors="cyan", linewidths=0.6)
        ax.plot(s["target_mm"][1], s["target_mm"][0], "c+", ms=12)
        ax.set_title(title); ax.set_xlabel("lateral (mm)"); ax.set_ylabel("depth (mm)")
        plt.colorbar(im, ax=ax, fraction=0.046, label="pressure / water peak")
    fig.suptitle(f"{F0/1e3:.0f} kHz | skull {th} mm ({'bumpy' if bumpy else 'flat'}) | target {d:.0f} mm deep", y=1.02)
    fig.tight_layout()
    fig.savefig(OUT_DIR / f"{name}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    runs = RUNS
    if len(sys.argv) > 1:                       # optional: run only some runs, e.g. "0:5" or "1,4,7"
        arg = sys.argv[1]
        if ":" in arg:
            a, b = arg.split(":"); runs = RUNS[int(a):int(b)]
        else:
            runs = [RUNS[int(k)] for k in arg.split(",")]
    csv_path = RES_DIR / "day4_sweep.csv"
    for F0, th, bumpy, d in runs:
        t0 = time.time()
        name = run_name(F0, th, bumpy, d)
        s = simulate(F0, th, bumpy, d)
        sW = focus_stats(s["pW"], s)
        rows = []
        for method, key in [("water", "pW"), ("naive", "pA"), ("time_reversal", "pB")]:
            st = focus_stats(s[key], s)
            rows.append(dict(
                run=name, frequency_kHz=F0 / 1e3, skull_thickness_mm=th,
                skull_shape="bumpy" if bumpy else "flat", target_depth_mm=d, method=method,
                peak_pct_of_water=round(st["peak"] / sW["peak"] * 100, 2),
                pressure_at_target_pct_of_water=round(st["at_target"] / sW["at_target"] * 100, 2),
                focus_shift_mm=round(st["shift"], 2),
                focal_area_all_mm2=round(st["area_all"], 1),
                focal_area_main_blob_mm2=round(st["area_main"], 1),
                focus_length_mm=round(st["length"], 1), focus_width_mm=round(st["width"], 1),
            ))
        new = not csv_path.exists()
        with open(csv_path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            if new: w.writeheader()
            w.writerows(rows)
        save_picture(s, F0, th, bumpy, d, name)
        print(f"{name}: naive {rows[1]['pressure_at_target_pct_of_water']}% / {rows[1]['focus_shift_mm']} mm | "
              f"TR {rows[2]['pressure_at_target_pct_of_water']}% / {rows[2]['focus_shift_mm']} mm "
              f"({time.time()-t0:.0f} s)", flush=True)
