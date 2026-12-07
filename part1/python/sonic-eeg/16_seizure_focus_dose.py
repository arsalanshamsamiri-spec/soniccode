"""
SONIC-EEG Day 16: find the seizure focus, then aim at it. How much does better aiming help?

Uses the Day 9 3D time-reversal field (focus3d/ernie3d_f0500kHz_z140_ang00_3d.npz).

Story: a seizure focus is a ~15 mm blob of overactive cortex. Low-intensity focused ultrasound
(neuromodulation) may calm it, but only where the dose lands. Where you aim depends on where you
THINK the focus is, and that depends on how well you localized it:
  * standard scalp EEG source localization: typical errors of about 10 mm or more (ASSUMPTION,
    a round number from the EEG source-imaging literature; change it below)
  * tABI (SONIC-EEG): limited by the ultrasound focus, ~5 mm (Allard et al. 2025 reported about
    5 mm resolution with strong currents; whether real brain waves give that is RQ2/RQ3, so this
    is an ASSUMPTION too)
The script sweeps the error from 0 to 20 mm, so the conclusion doesn't depend on those two numbers.

Treatment plan: a grid of focal spots covering a sphere of radius (focus radius + margin) around the
BELIEVED centre. Each spot is the Day 9 focus moved to that point.
Dose: intensity >= 1 W/cm^2 (pulse-average), the low end of human neuromodulation studies.
I = p^2 / (2 rho c) -> p >= 0.18 MPa in brain. At the Day 9 drive (1 MPa in water) the focus is 0.36 MPa.

SIMPLIFICATION (say it on the poster): each spot is the aim-point focus shifted in space. Real
steering changes the skull path a little for every spot. Shifts here are up to ~25 mm.

Run:   python 16_seizure_focus_dose.py
Saves: results/day16_seizure_dose.csv, results/day16_seizure_dose.png
"""
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ================= SETTINGS =================
DX_MM = 0.5
DRIVE_MPA = 1.0                 # same as Day 9
I_DOSE_W_CM2 = 1.0
RHO, C = 1046, 1546             # brain (Day 6 table)
FOCUS_RADIUS_MM = 7.5           # 15 mm seizure focus
ERR_EEG_MM, ERR_TABI_MM = 10.0, 5.0
ERRORS = np.arange(0, 21, 2.0)  # RMS 3D localization error, mm
MARGINS = (0.0, "match")        # margin = 0, or margin = the method's RMS error
SPOT_LAT_MM, SPOT_AX_MM = 3.0, 12.0   # spot spacing across / along the beam (focus is ~4 x 4 x 20 mm)
TRIALS = 300
SEED = 1
# ===========================================
HERE = Path(__file__).resolve().parent
RES = HERE / "results"; RES.mkdir(exist_ok=True)
rng = np.random.default_rng(SEED)
d = np.load(HERE / "focus3d" / "ernie3d_f0500kHz_z140_ang00_3d.npz")
lab, tgt = d["label"], np.array(d["target"])
p = d["time_reversal"].astype(np.float32) * DRIVE_MPA
P_DOSE = np.sqrt(2 * RHO * C * I_DOSE_W_CM2 * 1e4) / 1e6
BRAIN = np.isin(lab, [1, 2, 3])
vox_ml = DX_MM ** 3 / 1000

# the "stamp": where one spot gives a dose, as offsets from the aim point (brain voxels only near the focus)
dosed = p >= P_DOSE
dosed &= np.sqrt(sum((np.indices(p.shape)[k] - tgt[k]) ** 2 for k in range(3))) * DX_MM < 20  # drop scalp hot spots
off = np.argwhere(dosed) - tgt
print(f"Dose threshold {P_DOSE:.3f} MPa ({I_DOSE_W_CM2} W/cm^2); peak at aim {p[tuple(tgt)]:.3f} MPa; "
      f"one spot doses {len(off)*vox_ml*1000:.0f} uL")

# true seizure focus: sphere at the Day 9 target, brain voxels only
ii = np.indices(p.shape)
r_true = np.sqrt(sum((ii[k] - tgt[k]) ** 2 for k in range(3))) * DX_MM
FOCUS = (r_true <= FOCUS_RADIUS_MM) & BRAIN
n_focus = FOCUS.sum()
shape = np.array(p.shape)

def spots(center, radius_mm):
    """grid of aim points covering a sphere (axis 0 = along the beam)"""
    la = np.arange(-radius_mm, radius_mm + 1e-6, SPOT_LAT_MM)
    ax = np.arange(-radius_mm, radius_mm + 1e-6, SPOT_AX_MM) if radius_mm >= SPOT_AX_MM / 2 else np.array([0.0])
    pts = [(a, b, c) for a in ax for b in la for c in la if b * b + c * c <= (radius_mm + SPOT_LAT_MM / 2) ** 2]
    return np.round(center + np.array(pts) / DX_MM).astype(int)

def treat(believed, margin_mm):
    cover = np.zeros(p.shape, bool)
    sp = spots(believed, FOCUS_RADIUS_MM + margin_mm)
    for s in sp:
        q = off + s
        ok = np.all((q >= 0) & (q < shape), axis=1)
        q = q[ok]
        cover[q[:, 0], q[:, 1], q[:, 2]] = True
    return cover, len(sp)

rows = []
for err in ERRORS:
    for margin in MARGINS:
        m_mm = err if margin == "match" else margin
        cov_f, healthy, nsp = [], [], []
        for _ in range(TRIALS):
            e = rng.normal(0, err / np.sqrt(3), 3) / DX_MM          # RMS 3D error = err
            believed = tgt + e
            cover, n = treat(believed, m_mm)
            cov_f.append((cover & FOCUS).sum() / n_focus)
            healthy.append((cover & BRAIN & ~FOCUS).sum() * vox_ml)
            nsp.append(n)
        rows.append(dict(rms_error_mm=err, margin=("= error" if margin == "match" else "none"), margin_mm=m_mm,
                         spots=int(np.mean(nsp)),
                         focus_covered_pct_mean=round(100 * np.mean(cov_f), 1),
                         focus_covered_pct_p10=round(100 * np.percentile(cov_f, 10), 1),
                         healthy_brain_dosed_mL_mean=round(np.mean(healthy), 2)))
        print(f"  error {err:4.0f} mm, margin {rows[-1]['margin']:<8}: {rows[-1]['spots']:3d} spots, "
              f"focus covered {rows[-1]['focus_covered_pct_mean']:5.1f}% (worst 10%: {rows[-1]['focus_covered_pct_p10']:5.1f}%), "
              f"healthy brain dosed {rows[-1]['healthy_brain_dosed_mL_mean']:.2f} mL")

with open(RES / "day16_seizure_dose.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

# ---------------- figure ----------------
fig, axs = plt.subplots(1, 2, figsize=(13, 5))
for margin, ls in (("none", "-"), ("= error", "--")):
    m = [r for r in rows if r["margin"] == margin]
    x = [r["rms_error_mm"] for r in m]
    axs[0].plot(x, [r["focus_covered_pct_mean"] for r in m], "k", ls=ls, lw=2, label=f"margin {margin} (mean)")
    axs[0].fill_between(x, [r["focus_covered_pct_p10"] for r in m], [r["focus_covered_pct_mean"] for r in m],
                        color="grey", alpha=0.15)
    axs[1].plot(x, [r["healthy_brain_dosed_mL_mean"] for r in m], "k", ls=ls, lw=2, label=f"margin {margin}")
for a in axs:
    a.axvline(ERR_TABI_MM, c="#2a9d8f", lw=2, alpha=0.7); a.axvline(ERR_EEG_MM, c="#e76f51", lw=2, alpha=0.7)
    a.text(ERR_TABI_MM, 0.5, transform=a.get_xaxis_transform(), s= " SONIC-EEG\n (assumed)", color="#2a9d8f", fontsize=9)
    a.text(ERR_EEG_MM, 0.5, transform=a.get_xaxis_transform(), s= " scalp EEG\n (assumed)", color="#e76f51", fontsize=9)
    a.set_xlabel("localization error, RMS (mm)"); a.legend(fontsize=9)
axs[0].set_ylabel("% of seizure focus that gets the dose"); axs[0].set_ylim(0, 102)
axs[0].set_title("15 mm seizure focus: how much gets treated\n(shaded down to the worst 10% of patients, no-margin plan)")
axs[1].set_ylabel("healthy brain also dosed (mL)")
axs[1].set_title("Cost of a safety margin: healthy brain treated")
fig.tight_layout(); fig.savefig(RES / "day16_seizure_dose.png", dpi=130); plt.close(fig)
print("Saved results/day16_seizure_dose.csv and .png")
