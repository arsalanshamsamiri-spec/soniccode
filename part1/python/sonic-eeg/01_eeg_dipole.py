"""
SONIC-EEG starter 1: simulate one brain source and see what the EEG sees.

What it does:
  - builds a simple 4-layer spherical head (brain, CSF, skull, scalp) in MNE-Python
  - places one current dipole (a small patch of active cortex) under the
    occipital (back-of-head) electrodes, where alpha waves come from
  - computes the voltage it makes at 62 standard EEG electrode positions
  - prints the peak voltage and saves a scalp map (topomap) picture into the
    "topomaps" folder next to this script

Check: a realistic source (10-50 nA*m) should give scalp voltages of
roughly 1 to tens of microvolts, which is what real EEG shows.

Run:  python 01_eeg_dipole.py
"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne

# ================= SETTINGS: change these for your experiments =================
AMPLITUDE_NAM = 20.0     # dipole strength [nA*m]            (try 10, 20, 50, 100)
DISTANCE_MM = 65.0       # distance behind head centre [mm]  (smaller = deeper; try 65, 50, 35)
SKULL_SIGMA = 0.004      # skull conductivity [S/m]          (try 0.002, 0.004, 0.008)
COLOR_LIMIT_UV = 30.0    # fixed colour scale [uV] so pictures can be compared
# ==============================================================================

# 1) Standard 62-channel EEG cap (10-10 system)
try:
    montage = mne.channels.make_standard_montage("colin27_1020")   # newer MNE name
except ValueError:
    montage = mne.channels.make_standard_montage("standard_1020")  # older MNE name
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

# 2) Simple head: 4 nested spheres (brain / CSF / skull / scalp), fitted to the cap
sphere = mne.make_sphere_model(r0="auto", head_radius="auto", info=info,
                               relative_radii=(0.90, 0.92, 0.97, 1.0),
                               sigmas=(0.33, 1.0, SKULL_SIGMA, 0.33))  # S/m

# 3) One dipole behind and slightly above the head centre (visual cortex),
#    pointing outward (radial).
center = sphere["r0"]
pos = center + np.array([0.0, -DISTANCE_MM / 1000, 0.01])          # metres (x=right, y=front, z=up)
ori = (pos - center) / np.linalg.norm(pos - center)     # point away from centre
amplitude_nAm = AMPLITUDE_NAM
dip = mne.Dipole(times=np.array([0.0]), pos=pos[None, :],
                 amplitude=np.array([amplitude_nAm * 1e-9]),
                 ori=ori[None, :], gof=np.array([100.0]))

# 4) Forward model: how that dipole shows up at every electrode
fwd, stc = mne.make_forward_dipole(dip, sphere, info)
gain = fwd["sol"]["data"][:, 0]                         # volts per (A*m)
volts = gain * amplitude_nAm * 1e-9
uv = volts * 1e6

print(f"Dipole strength: {amplitude_nAm} nA*m")
print(f"Peak |voltage|: {np.abs(uv).max():.2f} microvolts at {ch_names[np.argmax(np.abs(uv))]}")
print("Real EEG alpha is usually ~10-50 microvolts, so a value of a few to tens of uV is realistic.")

# 5) Scalp map
# A FIXED colour scale (same for every run) so pictures from different
# experiments can be compared by eye. Raise COLOR_LIMIT_UV if colours saturate.
fig, ax = plt.subplots(figsize=(4.6, 4))
im, _ = mne.viz.plot_topomap(uv, info, axes=ax, show=False, cmap="RdBu_r",
                             vlim=(-COLOR_LIMIT_UV, COLOR_LIMIT_UV))
fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="microvolts")
ax.set_title(f"{amplitude_nAm:.0f} nA*m, {DISTANCE_MM:.0f} mm behind centre, "
             f"skull {SKULL_SIGMA} S/m", fontsize=9)

# One picture per run, saved in the "topomaps" folder next to this script.
# The name holds every setting, zero-padded so files sort in order
# (amplitude first, then distance, then skull conductivity) and so
# experiments never overwrite each other.
out_dir = Path(__file__).resolve().parent / "topomaps"
out_dir.mkdir(exist_ok=True)
out_png = out_dir / (f"amp{amplitude_nAm:05.1f}nAm_dist{DISTANCE_MM:03.0f}mm_"
                     f"skull{SKULL_SIGMA:.4f}.png")
fig.savefig(out_png, dpi=150, bbox_inches="tight")
print(f"Saved {out_png}")
