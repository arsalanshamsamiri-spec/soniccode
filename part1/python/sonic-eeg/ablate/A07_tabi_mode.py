"""
SONIC-EEG Ablate A07: does the big helmet still do tABI, and how well?

Compares the Day 9 patch (32 x 32 elements, 1.5 mm pitch, focus 45 mm away) with the
full Ablate helmet, both scaled to the same peak pressure in the brain (imaging mode).
For each, a cortical sheet source (Day 7b: sharp-edged grey matter, carrier phase kept)
is placed at the focus, and we compute:
  * focus size (-6 dB) and volume: the tABI resolution
  * tagged signal from the sheet, relative to the patch, for sheet thickness 1.5/2.5/3 mm
    and two orientations (sheet facing the helmet, or edge-on as in a sulcus wall)
  * how far apart two sources must be to be told apart (scan across two sheets)
Water-only Rayleigh fields (no skull), so this is about the focus shape. Skull loss
is the same for both up to their transmission (A02 vs Day 9).

Run:   python A07_tabi_mode.py        (no ernie needed; about 1-3 min)
Saves: results/A07_tabi_mode.csv, figures/A07_tabi_mode.png
"""
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import ablate_common as A

h = 0.25
ax_ = np.arange(-12, 12 + h, h)          # across
az_ = np.arange(-25, 25 + h, h)          # along the beam (+ = away from the array)

# patch: flat 32x32, 1.5 mm pitch, 45 mm in front of the focus (array on -z side)
g = (np.arange(32) - 15.5) * 1.5
X, Y = np.meshgrid(g, g)
patch = np.c_[X.ravel(), Y.ravel(), np.full(X.size, -45.0)]
helmet, _ = A.helmet_layout(np.array([0, 0, -1.0]))     # cap opening toward -z, like the patch

def plane_field(pos, d_el):
    """Field on the x-z plane (y = 0) through the focus. rayleigh_field tilts each element to face
    the focus; for the flat patch that tilt is under 25 deg, fine for the focus shape.
    The patch's 1.5 mm square elements are modelled as 1.5 mm discs."""
    Xp, Zp = np.meshgrid(ax_, az_, indexing="ij")
    obs = np.c_[Xp.ravel(), np.zeros(Xp.size), Zp.ravel()]
    return A.rayleigh_field(pos, d_el, np.zeros(3), obs, sub=2).reshape(Xp.shape)


t0 = time.time()
F = {"patch": plane_field(patch, 1.5), "helmet": plane_field(helmet, A.EL_D_MM)}
print(f"fields {time.time()-t0:.0f} s")
for k in F:
    F[k] /= np.abs(F[k]).max()                 # same peak in brain (1 = imaging cap)

rows = []
for k, p in F.items():
    a = np.abs(p)
    i0, j0 = np.unravel_index(np.argmax(a), a.shape)
    wx = np.ptp(ax_[a[:, j0] >= 0.5]); wz = np.ptp(az_[a[i0, :] >= 0.5])
    vol = np.pi / 6 * wx * wx * wz
    for t_mm in (1.5, 2.5, 3.0):
        for orient in ("facing", "edge_on"):
            # sheet: 10 mm wide patch of uniform dipole density, thickness t, centred on the peak
            Xp, Zp = np.meshgrid(ax_ - ax_[i0], az_ - az_[j0], indexing="ij")
            if orient == "facing":      # sheet normal along the beam
                sheet = (np.abs(Zp) <= t_mm / 2) & (np.abs(Xp) <= 5)
            else:                       # sheet normal across the beam
                sheet = (np.abs(Xp) <= t_mm / 2) & (np.abs(Zp) <= 5)
            # integrate over y too: field is ~separable near focus; use the x-profile as the y weight
            wy = a[:, j0][np.abs(ax_ - ax_[i0]) <= 5].sum() * h
            sig = abs((p * sheet).sum() * h * h) * wy
            rows.append(dict(array=k, focus_width_mm=round(wx, 2), focus_length_mm=round(wz, 2),
                             focus_volume_mm3=round(vol, 1), sheet_mm=t_mm, orientation=orient, signal_rel=sig))
ref = {(r["sheet_mm"], r["orientation"]): r["signal_rel"] for r in rows if r["array"] == "patch"}
for r in rows:
    r["signal_vs_patch"] = round(r["signal_rel"] / ref[(r["sheet_mm"], r["orientation"])], 3)
    r["signal_rel"] = round(r["signal_rel"], 5)

# two-source separation: two 2.5 mm facing sheets, scan the focus across; smallest gap with a >=20 % dip
sep = {}
for k, p in F.items():
    a = np.abs(p); i0, j0 = np.unravel_index(np.argmax(a), a.shape)
    prof = a[:, j0]
    sep[k] = None
    for gap in np.arange(1.0, 20.0, 0.5):
        s = np.zeros_like(ax_); s[np.abs(np.abs(ax_) - gap / 2) <= 1.25] = 1
        scan = np.convolve(s, prof[::-1], mode="same")
        mid = scan[len(ax_) // 2]; pk = scan.max()
        if pk > 0 and mid <= 0.8 * pk:
            sep[k] = gap; break
for r in rows:
    r["two_source_separation_mm"] = sep[r["array"]]
A.write_csv(A.RES / "A07_tabi_mode.csv", rows)
for r in rows:
    if r["sheet_mm"] == 2.5:
        print(r)

fig, axs = plt.subplots(1, 3, figsize=(15, 4.2))
for a, k in zip(axs[:2], ("patch", "helmet")):
    im = a.imshow(np.abs(F[k]).T, extent=[ax_[0], ax_[-1], az_[-1], az_[0]], cmap="inferno", aspect="auto")
    r = next(x for x in rows if x["array"] == k)
    a.set_title(f"{k}: focus {r['focus_width_mm']} x {r['focus_length_mm']} mm"); a.set_xlabel("across (mm)"); a.set_ylabel("along beam (mm)")
    plt.colorbar(im, ax=a, fraction=0.046)
lbl = [f"{r['sheet_mm']} mm\n{r['orientation']}" for r in rows if r["array"] == "helmet"]
val = [r["signal_vs_patch"] for r in rows if r["array"] == "helmet"]
axs[2].bar(range(len(val)), val, color="#4a9d5b"); axs[2].axhline(1, c="k", ls="--")
axs[2].set_xticks(range(len(val))); axs[2].set_xticklabels(lbl, fontsize=7)
axs[2].set_ylabel("tagged signal, helmet / patch"); axs[2].set_title("same peak pressure in brain")
fig.suptitle(f"A07 tABI mode | two sources separable at: patch {sep['patch']} mm, helmet {sep['helmet']} mm")
fig.tight_layout(); fig.savefig(A.FIG / "A07_tabi_mode.png", dpi=140); plt.close(fig)
