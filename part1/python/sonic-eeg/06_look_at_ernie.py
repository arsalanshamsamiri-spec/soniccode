"""
SONIC-EEG: look inside the real head (SimNIBS "ernie") and measure its skull.

Reads m2m_ernie/final_tissues.nii.gz, a 1 mm voxel map in which every voxel
has a tissue label (scalp, compact bone, spongy bone, CSF, gray matter, ...).
This voxel map is what next week's 3D k-Wave simulation will be built from.

Saves (in the "ernie" folder next to this script):
  ernie_slices.png            three cuts through the head, colored by tissue
  ernie_skull_thickness.png   skull thickness over the top and back of the head
  ernie_skull_thickness.csv   the thickness numbers

Run:  python 06_look_at_ernie.py  "C:/path/to/m2m_ernie"
      (needs:  pip install nibabel)
"""
from pathlib import Path
import sys, csv
import numpy as np
import nibabel as nib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm

M2M = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("m2m_ernie")
OUT = Path(__file__).resolve().parent / "ernie"
OUT.mkdir(exist_ok=True)

# label number -> (name, color) from final_tissues_LUT.txt
LUT = {0: ("background", "#000000"), 1: ("white matter", "#e6e6e6"), 2: ("gray matter", "#818181"),
       3: ("CSF", "#68a3ff"), 4: ("bone", "#ffefb3"), 5: ("scalp", "#ffa685"), 6: ("eyes", "#fff000"),
       7: ("compact bone", "#ffefb3"), 8: ("spongy bone", "#ff8a39"), 9: ("blood", "#00418e"),
       10: ("muscle", "#00760e")}
BONE = [4, 7, 8]

img = nib.as_closest_canonical(nib.load(M2M / "final_tissues.nii.gz"))   # axes become left->right, back->front, bottom->top
lab = np.asarray(img.dataobj).squeeze().astype(int)
vox_mm = img.header.get_zooms()[:3]
print(f"grid {lab.shape} voxels of {vox_mm} mm")
for k, (name, _) in LUT.items():
    n = int((lab == k).sum())
    if n and k:
        print(f"  {name:13s} {n * np.prod(vox_mm) / 1000:8.1f} cm^3")

# ---------- picture 1: three slices ----------
keys = sorted(LUT)
cmap = ListedColormap([LUT[k][1] for k in keys])
norm = BoundaryNorm(np.arange(len(keys) + 1) - 0.5, len(keys))
idx = np.searchsorted(keys, lab)                    # labels -> 0..10 for the colormap
head = np.argwhere(lab > 0)
cx, cy, cz = ((head.min(0) + head.max(0)) // 2)
fig, axs = plt.subplots(1, 3, figsize=(13, 4.8))
for ax, sl, title in zip(axs, [idx[cx, :, :].T, idx[:, cy, :].T, idx[:, :, cz + 25].T],
                         ["side view (sagittal)", "front view (coronal)", "top view (axial)"]):
    ax.imshow(sl, origin="lower", cmap=cmap, norm=norm, interpolation="nearest")
    ax.set_title(title); ax.axis("off")
handles = [plt.Rectangle((0, 0), 1, 1, color=LUT[k][1]) for k in [5, 7, 8, 3, 2, 1, 10, 9, 6]]
fig.legend(handles, [LUT[k][0] for k in [5, 7, 8, 3, 2, 1, 10, 9, 6]], loc="lower center", ncol=9, frameon=False)
fig.tight_layout(rect=(0, 0.07, 1, 1))
fig.savefig(OUT / "ernie_slices.png", dpi=150); plt.close(fig)

# ---------- skull thickness along rays from the head centre ----------
# For directions over the upper half of the head, walk outward 0.25 mm at a time and
# measure how much of the path is bone, and how much of that is spongy bone.
centre = np.array([cx, cy, cz + 20], float)
rows = []
for elev in range(10, 90, 10):              # degrees above the horizontal
    for azim in range(0, 360, 15):          # 0 = right, 90 = front, 180 = left, 270 = back
        e, a = np.radians(elev), np.radians(azim)
        u = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
        steps = np.arange(0, 140, 0.25)
        pts = np.round(centre + steps[:, None] * u / np.array(vox_mm)).astype(int)
        ok = np.all((pts >= 0) & (pts < lab.shape), axis=1)
        v = lab[tuple(pts[ok].T)]
        bone = np.isin(v, BONE)
        if not bone.any() or not (v == 5).any():
            continue
        rows.append(dict(elevation_deg=elev, azimuth_deg=azim,
                         bone_mm=round(bone.sum() * 0.25, 2),
                         spongy_mm=round((v == 8).sum() * 0.25, 2),
                         scalp_mm=round((v == 5).sum() * 0.25, 2)))
with open(OUT / "ernie_skull_thickness.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
bone = np.array([r["bone_mm"] for r in rows])
print(f"skull thickness along {len(rows)} directions: mean {bone.mean():.1f} mm, "
      f"range {bone.min():.1f}-{bone.max():.1f} mm, middle half {np.percentile(bone, 25):.1f}-{np.percentile(bone, 75):.1f} mm")

# ---------- picture 2: thickness map + histogram ----------
E = np.array([r["elevation_deg"] for r in rows]); A = np.array([r["azimuth_deg"] for r in rows])
fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
sc = axs[0].scatter(A, E, c=bone, s=90, marker="s", cmap="viridis")
axs[0].set_xlabel("direction around the head (degrees: 0 right, 90 front, 180 left, 270 back)")
axs[0].set_ylabel("height (degrees above horizontal)")
fig.colorbar(sc, ax=axs[0], label="skull thickness along the ray (mm)")
axs[1].hist(bone, bins=20, color="#2a78d6", edgecolor="white")
axs[1].axvspan(3, 9, color="#eb6834", alpha=0.12, label="range tested on Day 4 (3-9 mm)")
axs[1].set_xlabel("skull thickness (mm)"); axs[1].set_ylabel("number of directions"); axs[1].legend(frameon=False)
for ax in axs:
    ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig(OUT / "ernie_skull_thickness.png", dpi=150); plt.close(fig)
print(f"Saved pictures and CSV in {OUT}")
