"""
SONIC-EEG Day 6: focus ultrasound through ernie's REAL skull.

Same physics and same three tests as Day 4 (04_sweep_focus.py), but the
made-up wavy skull is replaced by a 2D slice cut out of ernie's head.
Each slice is an axial (horizontal) cut through the back of the head; the
array sits in water 3 mm behind the scalp and aims forward into the
occipital lobe (where the Day 2 Oz source lives).

Saves:
  ernie_focus/<run>.png        slice + water / naive / time-reversal maps
  ernie_focus/<run>_slice.npy  the tissue labels of the slice
  results/day6_ernie.csv       every number from every run (+ Model 1 prediction)

Run:  python 07_ernie_skull_focus.py m2m_ernie          (all runs)
      python 07_ernie_skull_focus.py m2m_ernie 0:2      (only some runs)
"""
from pathlib import Path
import csv, sys, time
import numpy as np
import nibabel as nib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import ndimage

from kwave.kgrid import kWaveGrid
from kwave.kmedium import kWaveMedium
from kwave.ksource import kSource
from kwave.ksensor import kSensor
from kwave_fast import kspaceFirstOrder   # compiled k-Wave engine wrapper (falls back to k-wave-python for other backends)

BACKEND = "fast"  # was "python"; "fast" = compiled C++ engine via kwave_fast.py (about 6x faster, same results)
DX = 0.3e-3
NX, NY = 256, 256
N_ELEMENTS = 64
PITCH_MM = 0.75
ARRAY_ROW = 10
GAP_MM = 3.0                 # water between array and the closest bit of scalp (as in Day 4)
TARGET_DEPTH_MM = 45.0

# ernie labels -> (sound speed m/s, density kg/m3, absorption dB/(MHz^1.5 cm))
# compact bone uses the Day 4 skull values; spongy bone is slower and lighter.
PROPS = {
    0: (1500, 1000, 0.0022),   # outside the head: coupling water
    1: (1546, 1046, 0.6),      # white matter  (Day 4 "brain")
    2: (1546, 1046, 0.6),      # gray matter
    3: (1504, 1007, 0.0022),   # CSF ~ water
    4: (2800, 1850, 8.0),      # bone (unspecified) -> compact
    5: (1610, 1090, 0.8),      # scalp
    6: (1532, 1010, 0.1),      # eye
    7: (2800, 1850, 8.0),      # compact bone
    8: (2300, 1700, 8.0),      # spongy bone
    9: (1578, 1050, 0.2),      # blood (venous sinuses)
    10: (1588, 1090, 0.8),     # muscle
}
BONE = [4, 7, 8]
BRAIN = [1, 2, 3]

# (frequency Hz, axial level z (voxel), beam angle from straight-forward (deg, + = toward the left), all bone compact?)
RUNS = []
for z in [125, 140, 155]:
    for ang in [0.0, 25.0]:
        RUNS.append((500e3, z, ang, False))
RUNS.append((500e3, 140, 0.0, True))      # Day-4-style skull: spongy bone treated as compact
RUNS.append((750e3, 140, 0.0, False))     # the "best frequency" from Day 4

HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "ernie_focus"; OUT_DIR.mkdir(exist_ok=True)
RES_DIR = HERE / "results"; RES_DIR.mkdir(exist_ok=True)


def load_ernie(m2m):
    img = nib.as_closest_canonical(nib.load(str(Path(m2m) / "final_tissues.nii.gz")))
    return np.asarray(img.dataobj).squeeze().astype(int)   # 1 mm voxels, axes: left->right, back->front, bottom->top


def cut_slice(lab, z, ang_deg):
    """Return a 256x256 label grid: rows = depth along the beam, cols = lateral."""
    xs = np.nonzero(lab.any((1, 2)))[0]
    head = lab[:, :, z] > 0
    ys = np.nonzero(head.any(0))[0]
    centre = np.array([(xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2])
    a = np.deg2rad(ang_deg)
    u = np.array([-np.sin(a), np.cos(a)])          # beam direction (forward, tilted to the subject's left)
    v = np.array([np.cos(a), np.sin(a)])           # lateral direction across the array
    rows = (np.arange(NX) - ARRAY_ROW) * DX * 1e3
    cols = (np.arange(NY) - NY // 2) * DX * 1e3

    def sample(origin):
        P = origin[:, None, None] + u[:, None, None] * rows[None, :, None] + v[:, None, None] * cols[None, None, :]
        coords = np.stack([P[0], P[1], np.full(P[0].shape, float(z))])
        return ndimage.map_coordinates(lab, coords, order=0, mode="constant", cval=0)

    # start far behind the head, then slide the array forward so the closest scalp is GAP_MM away
    origin = centre - u * 150.0
    g = sample(origin)
    half_ap = int(round(N_ELEMENTS * PITCH_MM / 2 / (DX * 1e3)))
    ap = g[:, NY // 2 - half_ap: NY // 2 + half_ap] > 0
    first = np.argmax(ap, axis=0)[ap.any(0)].min()          # first tissue row under the aperture
    shift_mm = (first - ARRAY_ROW) * DX * 1e3 - GAP_MM
    origin = origin + u * shift_mm
    g = sample(origin)
    return g, origin, u, v


def thickness_stats(g):
    """Skull thickness the beam crosses, averaged over the central +/-10 mm."""
    half = int(round(10 / (DX * 1e3)))
    cols = range(NY // 2 - half, NY // 2 + half + 1)
    bone = np.array([np.isin(g[:, c], BONE).sum() for c in cols]) * DX * 1e3
    spongy = np.array([(g[:, c] == 8).sum() for c in cols]) * DX * 1e3
    scalp = np.array([np.isin(g[:, c], [5, 9, 10]).sum() for c in cols]) * DX * 1e3
    # outer scalp only (stop at first bone): soft tissue before the skull
    return dict(skull_mean=bone.mean(), skull_min=bone.min(), skull_max=bone.max(),
                spongy_mean=spongy.mean(), soft_mean=scalp.mean())


def simulate(F0, g, all_compact):
    kgrid = kWaveGrid([NX, NY], [DX, DX])
    x_mm = np.arange(NX) * DX * 1e3
    y_mm = (np.arange(NY) - NY // 2) * DX * 1e3
    c = np.zeros((NX, NY)); rho = np.zeros((NX, NY)); alpha = np.zeros((NX, NY))
    for k, (ck, rk, ak) in PROPS.items():
        if all_compact and k == 8:
            ck, rk, ak = PROPS[7]
        m = g == k
        c[m], rho[m], alpha[m] = ck, rk, ak
    medium = kWaveMedium(sound_speed=c, density=rho, alpha_coeff=alpha, alpha_power=1.5)

    dt = 0.3 * DX / 2800.0
    Nt = int(np.ceil(2.0 * (NX * DX) / 1500.0 / dt))
    kgrid.setTime(Nt, dt)
    t = np.arange(Nt) * dt

    elem_cols = (NY // 2 + (np.arange(N_ELEMENTS) - (N_ELEMENTS - 1) / 2)
                 * PITCH_MM / (DX * 1e3)).round().astype(int)
    array_mask = np.zeros((NX, NY), dtype=bool); array_mask[ARRAY_ROW, elem_cols] = True
    target_row = ARRAY_ROW + int(round(TARGET_DEPTH_MM / (DX * 1e3)))
    target_col = NY // 2
    target_mm = (x_mm[target_row], y_mm[target_col])
    ramp = np.clip(t / (3 / F0), 0, 1)

    def run_beam(phases, med):
        source = kSource(); source.p_mask = array_mask
        source.p = ramp[None, :] * np.sin(2 * np.pi * F0 * t[None, :] + phases[:, None])
        sensor = kSensor(mask=np.ones((NX, NY), dtype=bool), record=["p_max"])
        out = kspaceFirstOrder(kgrid, med, source, sensor, pml_size=20, quiet=True, backend=BACKEND)
        return np.asarray(out["p_max"]).reshape((NX, NY))

    elem_y_mm = y_mm[elem_cols]; elem_x_mm = x_mm[ARRAY_ROW]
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
    return dict(pW=pW, pA=pA, pB=pB, label=g, x_mm=x_mm, y_mm=y_mm,
                target=(target_row, target_col), target_mm=target_mm)


def focus_stats(p, s, inside):
    x_mm, y_mm = s["x_mm"], s["y_mm"]
    tr, tc = s["target"]
    pb = np.where(inside, p, 0)
    i, j = np.unravel_index(np.argmax(pb), pb.shape)
    shift = np.hypot(x_mm[i] - s["target_mm"][0], y_mm[j] - s["target_mm"][1])
    half = pb >= 0.5 * pb[i, j]
    lab, _ = ndimage.label(half)
    blob = lab == lab[i, j]
    rows_b, cols_b = np.nonzero(blob)
    return dict(peak=pb[i, j], at_target=p[tr, tc], shift=shift,
                area_main=blob.sum() * (DX * 1e3) ** 2,
                length=(rows_b.max() - rows_b.min() + 1) * DX * 1e3,
                width=(cols_b.max() - cols_b.min() + 1) * DX * 1e3)


def model1(f_mhz, t_mm, z_mm, S=1.0):
    return 88.9 * np.exp(-1.209 * f_mhz) * np.exp(-0.0481 * t_mm) * np.exp(0.0033 * z_mm) * S


def run_name(F0, z, ang, all_compact):
    return f"ernie_f{F0/1e3:04.0f}kHz_z{z:03d}_ang{ang:02.0f}{'_allcompact' if all_compact else ''}"


COLORS = {0: (0.05, 0.05, 0.2), 5: (1.0, 0.65, 0.52), 10: (0.85, 0.45, 0.4), 9: (0.7, 0.1, 0.15),
          7: (1.0, 0.93, 0.70), 4: (1.0, 0.93, 0.70), 8: (0.85, 0.75, 0.45), 3: (0.41, 0.64, 1.0),
          2: (0.55, 0.55, 0.55), 1: (0.85, 0.85, 0.85), 6: (0.3, 0.8, 0.3)}


def save_picture(s, title, name):
    pW, pA, pB, g = s["pW"], s["pA"], s["pB"], s["label"]
    x_mm, y_mm = s["x_mm"], s["y_mm"]
    ext = [y_mm[0], y_mm[-1], x_mm[-1], x_mm[0]]
    fig, axs = plt.subplots(1, 4, figsize=(17, 4.6))
    rgb = np.zeros(g.shape + (3,))
    for k, col in COLORS.items():
        rgb[g == k] = col
    axs[0].imshow(rgb, extent=ext); axs[0].set_title("ernie slice (tissues)")
    axs[0].plot([y_mm[0] + 14.4, y_mm[-1] - 14.4], [x_mm[ARRAY_ROW]] * 2, "w-", lw=3)
    vmax = pW.max()
    skull_edge = np.isin(g, BONE).astype(float)
    for ax, p, t in zip(axs[1:], [pW, pA, pB], ["Water only (ideal)", "A) Naive delays through ernie",
                                                 "B) Time reversal through ernie"]):
        im = ax.imshow(p / vmax, extent=ext, cmap="inferno", vmin=0, vmax=1 if p is pW else 0.6)
        if p is not pW:
            ax.contour(y_mm, x_mm, skull_edge, levels=[0.5], colors="cyan", linewidths=0.6)
            ax.contour(y_mm, x_mm, (g > 0).astype(float), levels=[0.5], colors="white", linewidths=0.4)
        ax.set_title(t)
        plt.colorbar(im, ax=ax, fraction=0.046, label="pressure / water peak")
    for ax in axs:
        ax.plot(s["target_mm"][1], s["target_mm"][0], "c+", ms=12)
        ax.set_xlabel("lateral (mm)"); ax.set_ylabel("depth from array (mm)")
    fig.suptitle(title, y=1.02)
    fig.tight_layout()
    fig.savefig(OUT_DIR / f"{name}.png", dpi=140, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    lab = load_ernie(sys.argv[1] if len(sys.argv) > 1 else "m2m_ernie")
    runs = RUNS
    if len(sys.argv) > 2:
        arg = sys.argv[2]
        if ":" in arg:
            a, b = arg.split(":"); runs = RUNS[int(a):int(b)]
        else:
            runs = [RUNS[int(k)] for k in arg.split(",")]
    csv_path = RES_DIR / "day6_ernie.csv"
    for F0, z, ang, all_compact in runs:
        t0 = time.time()
        name = run_name(F0, z, ang, all_compact)
        g, origin, u, v = cut_slice(lab, z, ang)
        np.save(OUT_DIR / f"{name}_slice.npy", g)
        th = thickness_stats(g)
        s = simulate(F0, g, all_compact)
        inside = np.isin(g, BRAIN)
        sW = focus_stats(s["pW"], s, inside)
        pred = model1(F0 / 1e6, th["skull_mean"], TARGET_DEPTH_MM)
        tr_, tc_ = s["target"]
        rows = []
        for method, key in [("water", "pW"), ("naive", "pA"), ("time_reversal", "pB")]:
            st = focus_stats(s[key], s, inside)
            rows.append(dict(
                run=name, frequency_kHz=F0 / 1e3, axial_level_z=z, beam_angle_deg=ang,
                spongy_as_compact=all_compact, method=method,
                skull_mean_mm=round(th["skull_mean"], 2), skull_min_mm=round(th["skull_min"], 2),
                skull_max_mm=round(th["skull_max"], 2), spongy_mean_mm=round(th["spongy_mean"], 2),
                soft_tissue_mm=round(th["soft_mean"], 2), target_tissue=int(g[tr_, tc_]),
                peak_pct_of_water=round(st["peak"] / sW["peak"] * 100, 2),
                pressure_at_target_pct_of_water=round(st["at_target"] / sW["at_target"] * 100, 2),
                model1_prediction_pct=round(pred, 1),
                focus_shift_mm=round(st["shift"], 2), focal_area_main_blob_mm2=round(st["area_main"], 1),
                focus_length_mm=round(st["length"], 1), focus_width_mm=round(st["width"], 1),
                array_origin_vox=f"{origin[0]:.1f};{origin[1]:.1f};{z}", beam_dir=f"{u[0]:.3f};{u[1]:.3f}",
            ))
        new = not csv_path.exists()
        with open(csv_path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            if new: w.writeheader()
            w.writerows(rows)
        title = (f"ernie | {F0/1e3:.0f} kHz | level z={z} | aim {ang:.0f} deg | skull {th['skull_mean']:.1f} mm "
                 f"(spongy {th['spongy_mean']:.1f}){' | spongy treated as compact' if all_compact else ''}")
        save_picture(s, title, name)
        print(f"{name}: skull {th['skull_mean']:.1f} mm | naive {rows[1]['pressure_at_target_pct_of_water']}% / "
              f"{rows[1]['focus_shift_mm']} mm | TR {rows[2]['pressure_at_target_pct_of_water']}% / "
              f"{rows[2]['focus_shift_mm']} mm | Model 1 {pred:.1f}% ({time.time()-t0:.0f} s)", flush=True)
