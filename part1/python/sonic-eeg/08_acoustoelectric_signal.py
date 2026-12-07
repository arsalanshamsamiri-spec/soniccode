"""
SONIC-EEG Day 7: the acoustoelectric signal V_AE at the Oz source.

Puts Day 2 and Day 6 together:
  * Day 2 (01/03): the Oz dipole (20 nA*m, radial, 65 mm behind the head centre)
    and the 4-sphere EEG lead field from MNE.
  * Day 6 (07): the ultrasound pressure that reaches the occipital lobe through
    ernie's real skull (water only / naive delays / time reversal).

The acoustoelectric effect: ultrasound pressure P changes tissue resistivity by
  delta_rho / rho = -K * P,   K = 0.034 % per MPa  (= 3.4e-10 per Pa)
so the brain current J flowing through the focus creates an extra voltage at
every electrode i, oscillating at the ultrasound frequency:

  V_AE(i) = K * sum over voxels of  P(r) * [rho * lead_field_i(r)] . J(r) * dV

MNE's EEG gain G_i(r) (volts per A*m) already equals rho * lead field
(reciprocity), and J dV over a small patch of cortex is a little dipole q_k.
So the sum becomes
  V_AE(i) = K * sum_k  P_k * G_i(r_k) . q_k        and, with no ultrasound,
  V_EEG(i) =     sum_k        G_i(r_k) . q_k        (the normal Day 2 EEG).

The source is spread over a patch of cortex (a 3D Gaussian, SOURCE_SIGMA_MM),
so the answer depends on how well the focus covers it.

Run:  ./run.sh 08_acoustoelectric_signal.py m2m_ernie         (Oz slice, z140 0 deg)
      ./run.sh 08_acoustoelectric_signal.py m2m_ernie 0:6     (the six 500 kHz slices)
      ./run.sh 08_acoustoelectric_signal.py m2m_ernie all     (all 8 Day 6 runs)
  The pressure maps are saved in ae_signal/ the first time (about 80 s per run),
  so running again with new settings below takes seconds.

Saves:
  ae_signal/<run>_pressure.npz   pressure maps from k-Wave (cache)
  ae_signal/<run>_vae.png        pressure + source, EEG map, V_AE map, Oz bar chart
  results/day7_vae.csv           every number from every run
"""
from pathlib import Path
import csv, sys, time, importlib.util
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import ndimage
import mne

mne.set_log_level("ERROR")

# ================= SETTINGS: change these for your experiments =================
K_PER_MPA = 0.034e-2      # acoustoelectric constant: 0.034 % per MPa (try 0.02e-2 to 0.05e-2)
P_FREE_MPA = 1.0          # peak pressure of the water-only beam [MPa] (Allard et al. used about 1 MPa)
AMPLITUDE_NAM = 20.0      # Oz source strength [nA*m]   (Day 2 default)
DISTANCE_MM = 65.0        # source distance behind head centre [mm]   (Day 2 default)
SKULL_SIGMA = 0.004       # skull conductivity [S/m]    (Day 2 default)
SOURCE_SIGMA_MM = 3.0     # size of the active cortex patch (Gaussian sigma) [mm] (try 1.5 to 6)
VOXEL_MM = 1.0            # step of the voxel sum [mm]
# ==============================================================================
K = K_PER_MPA / 1e6       # per Pa

HERE = Path(__file__).resolve().parent
OUT = HERE / "ae_signal"; OUT.mkdir(exist_ok=True)
RES = HERE / "results"; RES.mkdir(exist_ok=True)

# reuse the Day 6 code (slice cutting + k-Wave simulation) without copying it
_spec = importlib.util.spec_from_file_location("day6", HERE / "07_ernie_skull_focus.py")
day6 = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(day6)
DX_MM = day6.DX * 1e3

# ---------------- Day 2: EEG cap, sphere head, Oz source ----------------
try:
    montage = mne.channels.make_standard_montage("colin27_1020")
except ValueError:
    montage = mne.channels.make_standard_montage("standard_1020")
ch_names = [
    "Fp1", "Fpz", "Fp2", "AF7", "AF3", "AFz", "AF4", "AF8",
    "F7", "F5", "F3", "F1", "Fz", "F2", "F4", "F6", "F8",
    "FT7", "FC5", "FC3", "FC1", "FCz", "FC2", "FC4", "FC6", "FT8",
    "T7", "C5", "C3", "C1", "Cz", "C2", "C4", "C6", "T8",
    "TP7", "CP5", "CP3", "CP1", "CPz", "CP2", "CP4", "CP6", "TP8",
    "P7", "P5", "P3", "P1", "Pz", "P2", "P4", "P6", "P8",
    "PO7", "PO3", "POz", "PO4", "PO8", "O1", "Oz", "O2", "Iz",
]
info = mne.create_info(ch_names, sfreq=1000.0, ch_types="eeg")
info.set_montage(montage)
sphere = mne.make_sphere_model(r0="auto", head_radius="auto", info=info,
                               relative_radii=(0.90, 0.92, 0.97, 1.0),
                               sigmas=(0.33, 1.0, SKULL_SIGMA, 0.33))
center = np.asarray(sphere["r0"])
brain_r = sphere["layers"][0]["rad"]
src_pos = center + np.array([0.0, -DISTANCE_MM / 1000, 0.01])
src_ori = (src_pos - center) / np.linalg.norm(src_pos - center)     # radial, outward
OZ = ch_names.index("Oz")

# Local frame at the source, matching the 2D ultrasound slice:
#   beam axis  = inward (from the back of the head toward the front) = -src_ori
#   lateral    = left-right across the array (x)
#   out-of-plane = the third direction (roughly up)
e_beam = -src_ori
e_lat = np.array([1.0, 0.0, 0.0]); e_lat -= e_lat.dot(e_beam) * e_beam; e_lat /= np.linalg.norm(e_lat)
e_out = np.cross(e_beam, e_lat)

# Voxels of the active patch: 3D Gaussian weights that add up to 1
n = int(np.ceil(3 * SOURCE_SIGMA_MM / VOXEL_MM))
g1 = np.arange(-n, n + 1) * VOXEL_MM
B, L, O = np.meshgrid(g1, g1, g1, indexing="ij")
w = np.exp(-(B**2 + L**2 + O**2) / (2 * SOURCE_SIGMA_MM**2))
keep = (w > 1e-3 * w.max())
B, L, O, w = B[keep], L[keep], O[keep], w[keep]
pts = src_pos[None, :] + 1e-3 * (B[:, None] * e_beam + L[:, None] * e_lat + O[:, None] * e_out)
inside = np.linalg.norm(pts - center, axis=1) < brain_r - 0.5e-3     # stay inside the brain sphere
B, L, O, w, pts = B[inside], L[inside], O[inside], w[inside], pts[inside]
w /= w.sum()
q = AMPLITUDE_NAM * 1e-9 * w                                         # A*m carried by each voxel

dip = mne.Dipole(times=np.arange(len(pts), dtype=float), pos=pts, amplitude=q,
                 ori=np.repeat(src_ori[None, :], len(pts), 0), gof=np.full(len(pts), 100.0))
fwd, _ = mne.make_forward_dipole(dip, sphere, info)
G = fwd["sol"]["data"]                                               # (channels, voxels) volts per A*m
V_EEG = G @ q                                                        # volts, no ultrasound
print(f"Source patch: {len(pts)} voxels of {VOXEL_MM} mm, sigma {SOURCE_SIGMA_MM} mm, {AMPLITUDE_NAM} nA*m")
print(f"Normal EEG at Oz: {V_EEG[OZ]*1e6:.2f} uV (peak {np.abs(V_EEG).max()*1e6:.2f} uV at "
      f"{ch_names[int(np.argmax(np.abs(V_EEG)))]})")


def pressure_maps(lab, F0, z, ang, all_compact, name):
    """k-Wave pressure maps for one Day 6 run (cached in ae_signal/)."""
    f = OUT / f"{name}_pressure.npz"
    if f.exists():
        d = np.load(f)
        return {k: d[k] for k in d.files}
    g, origin, u, v = day6.cut_slice(lab, z, ang)
    s = day6.simulate(F0, g, all_compact)
    d = dict(pW=s["pW"], pA=s["pA"], pB=s["pB"], label=g, target=np.array(s["target"]))
    np.savez_compressed(f, **d)
    return d


def voxel_pressure(p2d, target):
    """Pressure [Pa] at each source voxel, read from the 2D slice.
    In-plane: interpolate the slice. Out of plane: assume the focus is as wide
    as it is laterally in the slice (a round array focuses the same way in both directions)."""
    tr, tc = target
    rows = tr + B / DX_MM
    cols = tc + L / DX_MM
    p_in = ndimage.map_coordinates(p2d, [rows, cols], order=1, mode="nearest")
    prof = p2d[tr, :]
    half = prof >= 0.5 * prof[tc]
    lab_, _ = ndimage.label(half)
    width_mm = max((lab_ == lab_[tc]).sum() * DX_MM, DX_MM)          # lateral -6 dB width at the target
    s_out = width_mm / 2.355
    return p_in * np.exp(-O**2 / (2 * s_out**2)), width_mm


def run(lab, F0, z, ang, all_compact):
    name = day6.run_name(F0, z, ang, all_compact)
    t0 = time.time()
    d = pressure_maps(lab, F0, z, ang, all_compact, name)
    scale = P_FREE_MPA * 1e6 / d["pW"].max()                         # k-Wave units -> Pa
    tr, tc = d["target"]
    rows, vae_maps = [], {}
    for method, key in [("water", "pW"), ("naive", "pA"), ("time_reversal", "pB")]:
        P2 = d[key] * scale
        Pk, width = voxel_pressure(P2, (tr, tc))
        V_AE = K * (G @ (Pk * q))                                    # the voxel sum, volts
        vae_maps[method] = V_AE
        P_eff = (Pk * w).sum()                                       # source-weighted pressure
        rows.append(dict(
            run=name, frequency_kHz=F0 / 1e3, axial_level_z=z, beam_angle_deg=ang,
            spongy_as_compact=all_compact, method=method,
            K_pct_per_MPa=K_PER_MPA * 100, water_peak_MPa=P_FREE_MPA,
            source_nAm=AMPLITUDE_NAM, source_sigma_mm=SOURCE_SIGMA_MM,
            pressure_at_source_MPa=round(P2[tr, tc] / 1e6, 4),
            pressure_over_patch_MPa=round(P_eff / 1e6, 4),
            focus_width_mm=round(width, 1),
            eeg_Oz_uV=round(V_EEG[OZ] * 1e6, 3),
            vae_Oz_nV=round(V_AE[OZ] * 1e9, 4),
            vae_peak_nV=round(np.abs(V_AE).max() * 1e9, 4),
            vae_peak_channel=ch_names[int(np.argmax(np.abs(V_AE)))],
            vae_over_eeg_ppm=round(V_AE[OZ] / V_EEG[OZ] * 1e6, 2),
        ))
    new = not (RES / "day7_vae.csv").exists()
    with open(RES / "day7_vae.csv", "a", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        if new: wr.writeheader()
        wr.writerows(rows)

    # ---------- picture ----------
    fig, axs = plt.subplots(1, 4, figsize=(18, 4.4))
    x_mm = (np.arange(day6.NX) - tr) * DX_MM; y_mm = (np.arange(day6.NY) - tc) * DX_MM
    im = axs[0].imshow(d["pB"] * scale / 1e6, extent=[y_mm[0], y_mm[-1], x_mm[-1], x_mm[0]], cmap="inferno")
    axs[0].contour(y_mm, x_mm, np.isin(d["label"], day6.BONE).astype(float), levels=[0.5], colors="cyan", linewidths=0.6)
    axs[0].add_patch(plt.Circle((0, 0), 2 * SOURCE_SIGMA_MM, fill=False, color="lime", lw=1.5))
    axs[0].set_xlim(-25, 25); axs[0].set_ylim(25, -45)
    axs[0].set_title("time-reversal pressure; green = active cortex")
    axs[0].set_xlabel("lateral (mm)"); axs[0].set_ylabel("depth from source (mm)")
    plt.colorbar(im, ax=axs[0], fraction=0.046, label="MPa")
    lim = np.abs(V_EEG).max() * 1e6
    im, _ = mne.viz.plot_topomap(V_EEG * 1e6, info, axes=axs[1], show=False, cmap="RdBu_r", vlim=(-lim, lim))
    plt.colorbar(im, ax=axs[1], fraction=0.046, label="microvolts"); axs[1].set_title("normal EEG (Day 2)")
    v = vae_maps["time_reversal"] * 1e9; lim = np.abs(v).max()
    im, _ = mne.viz.plot_topomap(v, info, axes=axs[2], show=False, cmap="PuOr_r", vlim=(-lim, lim))
    plt.colorbar(im, ax=axs[2], fraction=0.046, label="nanovolts"); axs[2].set_title(f"V_AE at {F0/1e3:.0f} kHz, time reversal")
    labels = ["water only\n(no skull)", "naive\ndelays", "time\nreversal"]
    vals = [r["vae_Oz_nV"] for r in rows]
    axs[3].bar(labels, vals, color=["#9bb", "#d77", "#7b7"])
    for i, val in enumerate(vals):
        axs[3].text(i, val, f"{val:.2f} nV", ha="center", va="bottom")
    axs[3].set_ylabel("V_AE at Oz (nV)"); axs[3].set_title("acoustoelectric signal at Oz")
    fig.suptitle(f"{name} | K={K_PER_MPA*100:.3f} %/MPa | water peak {P_FREE_MPA} MPa | "
                 f"{AMPLITUDE_NAM:.0f} nA*m source, sigma {SOURCE_SIGMA_MM} mm", y=1.03)
    fig.tight_layout(); fig.savefig(OUT / f"{name}_vae.png", dpi=140, bbox_inches="tight"); plt.close(fig)

    r = {x["method"]: x for x in rows}
    print(f"{name}: P at source naive {r['naive']['pressure_at_source_MPa']:.3f} / TR "
          f"{r['time_reversal']['pressure_at_source_MPa']:.3f} MPa | V_AE at Oz: water {r['water']['vae_Oz_nV']:.3f}, "
          f"naive {r['naive']['vae_Oz_nV']:.3f}, TR {r['time_reversal']['vae_Oz_nV']:.3f} nV "
          f"({time.time()-t0:.0f} s)", flush=True)


if __name__ == "__main__":
    lab = day6.load_ernie(sys.argv[1] if len(sys.argv) > 1 else "m2m_ernie")
    runs = [day6.RUNS[2]]                                            # default: Oz slice, z140, 0 deg, 500 kHz
    if len(sys.argv) > 2:
        arg = sys.argv[2]
        if arg == "all":
            runs = day6.RUNS
        elif ":" in arg:
            a, b = arg.split(":"); runs = day6.RUNS[int(a):int(b)]
        else:
            runs = [day6.RUNS[int(k)] for k in arg.split(",")]
    for F0, z, ang, all_compact in runs:
        run(lab, F0, z, ang, all_compact)
    print(f"Numbers in {RES / 'day7_vae.csv'}, pictures in {OUT}")
