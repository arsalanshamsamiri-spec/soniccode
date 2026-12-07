"""
SONIC-EEG: run the Day 2 experiments automatically.

Runs 01_eeg_dipole.py's forward model for every combination of
  dipole strength  x  distance behind head centre  x  skull conductivity
then saves:
  topomaps/*.png              one scalp map per run (same names as 01_eeg_dipole.py)
  results/day2_sweep.csv      every number from every run

Run:  python 03_sweep_dipole.py
"""
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne

mne.set_log_level("ERROR")

AMPLITUDES_NAM = [10.0, 20.0, 50.0, 100.0]
DISTANCES_MM = [65.0, 50.0, 35.0]          # smaller = deeper
SKULL_SIGMAS = [0.002, 0.004, 0.008]
COLOR_LIMIT_UV = 30.0

HERE = Path(__file__).resolve().parent
TOPO_DIR = HERE / "topomaps"
RES_DIR = HERE / "results"
TOPO_DIR.mkdir(exist_ok=True)
RES_DIR.mkdir(exist_ok=True)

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
elec_pos = np.array([info["chs"][i]["loc"][:3] for i in range(len(ch_names))])


def forward_uv(amplitude_nAm, distance_mm, skull_sigma):
    sphere = mne.make_sphere_model(r0="auto", head_radius="auto", info=info,
                                   relative_radii=(0.90, 0.92, 0.97, 1.0),
                                   sigmas=(0.33, 1.0, skull_sigma, 0.33))
    center = sphere["r0"]
    pos = center + np.array([0.0, -distance_mm / 1000, 0.01])
    ori = (pos - center) / np.linalg.norm(pos - center)
    dip = mne.Dipole(times=np.array([0.0]), pos=pos[None, :],
                     amplitude=np.array([amplitude_nAm * 1e-9]),
                     ori=ori[None, :], gof=np.array([100.0]))
    fwd, _ = mne.make_forward_dipole(dip, sphere, info)
    uv = fwd["sol"]["data"][:, 0] * amplitude_nAm * 1e-9 * 1e6
    brain_r_mm = sphere.radius * 0.90 * 1000
    src_r_mm = np.linalg.norm(pos - center) * 1000
    return uv, brain_r_mm, src_r_mm, center


rows = []
for amp in AMPLITUDES_NAM:
    for dist in DISTANCES_MM:
        for sig in SKULL_SIGMAS:
            uv, brain_r, src_r, center = forward_uv(amp, dist, sig)
            k = int(np.argmax(np.abs(uv)))
            peak = float(np.abs(uv[k]))
            # "Blur": how many electrodes see at least half the peak voltage,
            # and the spread (std. distance of |V|-weighted electrodes from the peak electrode).
            half = int((np.abs(uv) >= 0.5 * peak).sum())
            w = np.abs(uv) / np.abs(uv).sum()
            d_from_peak = np.linalg.norm(elec_pos - elec_pos[k], axis=1) * 1000
            spread_mm = float(np.sqrt((w * d_from_peak ** 2).sum()))
            rows.append(dict(
                amplitude_nAm=amp, distance_behind_center_mm=dist, skull_sigma_S_per_m=sig,
                brain_to_scalp_conductivity_ratio=round(0.33 / sig, 1),
                source_depth_below_brain_surface_mm=round(brain_r - src_r, 2),
                peak_abs_uV=round(peak, 4), peak_channel=ch_names[k],
                min_uV=round(float(uv.min()), 4), max_uV=round(float(uv.max()), 4),
                n_electrodes_above_half_peak=half, spread_mm=round(spread_mm, 2),
            ))
            fig, ax = plt.subplots(figsize=(4.6, 4))
            im, _ = mne.viz.plot_topomap(uv, info, axes=ax, show=False, cmap="RdBu_r",
                                         vlim=(-COLOR_LIMIT_UV, COLOR_LIMIT_UV))
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="microvolts")
            ax.set_title(f"{amp:.0f} nA*m, {dist:.0f} mm behind centre, skull {sig} S/m", fontsize=9)
            name = f"amp{amp:05.1f}nAm_dist{dist:03.0f}mm_skull{sig:.4f}.png"
            fig.savefig(TOPO_DIR / name, dpi=150, bbox_inches="tight")
            plt.close(fig)
            print(f"{name}: peak {peak:.2f} uV at {ch_names[k]}")

with open(RES_DIR / "day2_sweep.csv", "w", newline="") as f:
    wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    wr.writeheader()
    wr.writerows(rows)
print(f"Saved {len(rows)} runs to {RES_DIR / 'day2_sweep.csv'}")
