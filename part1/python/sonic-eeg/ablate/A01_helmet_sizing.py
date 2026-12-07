"""
SONIC-EEG Ablate A01: can a helmet kill a tumor by itself? Histotripsy array sizing.

Histotripsy destroys tissue mechanically once the peak negative pressure in the brain
passes the intrinsic cavitation threshold (~26 MPa; 24.7-30.6 MPa measured).
The question here is purely geometric: how big must the transmitting surface of the
helmet be, and how hard must each element push, to reach 26 MPa at a tumor
behind the skull?

Method (fast, runs on any laptop, no k-wave):
  * Rayleigh integral in water: every bit of the transmitting surface is a small piston
    source; add up the waves at each point near the target with time-reversal phases
    (each element fires so its wave arrives at the target in phase).
  * Focal gain G = p_focus / p_surface in water.
  * Skull loss: multiply by the transmission T. Day 9 (3D ernie, Oz) gave T = 0.36 for the
    small patch. Lu et al. 2024 found 0.42-0.55 for central targets with a full hemisphere.
  * Required surface pressure: p_surface = 26 MPa / (T * G).
  * EEG: the helmet keeps a 64-ish electrode cap, so each electrode leaves a hole in the
    transducer surface.

Linear acoustics only. At histotripsy pressures the focal wave shocks, which shifts the
numbers by tens of percent, not by factors. Confirm the final design with a nonlinear
k-wave run (see the design doc).

Run:   python A01_helmet_sizing.py      (about 15 s; already run once: see results/)
Saves: results/A01_helmet_designs.csv, results/A01_helmet_designs.png
"""
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

F0 = 500e3
C = 1500.0
LAM = C / F0
K = 2 * np.pi / LAM
P_THRESH = 26.0          # MPa, intrinsic histotripsy threshold (Michigan design value)
P_NANODROP = 10.8        # MPa, 50% threshold with nanodroplets at 500 kHz (gel phantom)
DS = LAM / 4             # surface sampling
HOLE_R = 6e-3            # radius of the hole each EEG electrode leaves in the array
KERF_FILL = 0.85         # fraction of tile area that is active ceramic

OUT = Path(__file__).resolve().parent / "results"; OUT.mkdir(exist_ok=True)


def fib_sphere(n):
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n); th = np.pi * (1 + 5 ** 0.5) * i
    return np.c_[np.sin(phi) * np.cos(th), np.sin(phi) * np.sin(th), np.cos(phi)]


def cap_points(R, half_angle_deg, eeg_spacing=None):
    """Points on a spherical cap (focus at the origin, cap above it), with EEG holes."""
    area = 2 * np.pi * R ** 2 * (1 - np.cos(np.deg2rad(half_angle_deg)))
    n = int(area / DS ** 2)
    u = fib_sphere(2 * n)
    u = u[u[:, 2] >= np.cos(np.deg2rad(half_angle_deg))]
    pts = u * R
    dA = area / len(pts)
    keep = np.ones(len(pts), bool)
    n_holes = 0
    if eeg_spacing:
        nh = max(1, int(round(area / eeg_spacing ** 2)))
        e = fib_sphere(2 * nh * 3); e = e[e[:, 2] >= np.cos(np.deg2rad(half_angle_deg))] * R
        e = e[: nh]; n_holes = len(e)
        for c in e:
            keep &= np.linalg.norm(pts - c, axis=1) > HOLE_R
    return pts[keep], dA * KERF_FILL, n_holes, area


def flat_points(side, depth):
    """Today's helmet patch: a flat square array at distance `depth` above the target."""
    g = np.arange(-side / 2, side / 2, DS) + DS / 2
    X, Y = np.meshgrid(g, g)
    pts = np.c_[X.ravel(), Y.ravel(), np.full(X.size, depth)]
    return pts, DS ** 2 * KERF_FILL, 0, side ** 2


def field(pts, dA, target, obs):
    """Rayleigh integral, unit surface pressure, phases focused on `target`. Returns |p|/p_s."""
    r_t = np.linalg.norm(pts - target, axis=1)
    phase = np.exp(1j * K * r_t)                      # time-reversal: cancel the path delay
    out = np.empty(len(obs))
    for i in range(0, len(obs), 64):
        o = obs[i:i + 64]
        r = np.linalg.norm(pts[None] - o[:, None], axis=2)
        out[i:i + 64] = np.abs((1j * K / (2 * np.pi)) * (np.exp(-1j * K * r) / r * phase[None]).sum(1) * dA)
    return out


designs = [
    # name, builder, skull transmission T used
    ("Today's patch (48 mm square, 45 mm deep)", lambda: flat_points(0.048, 0.045), 0.36),
    ("Crown cap R=110 mm, 50 deg, EEG holes", lambda: cap_points(0.110, 50, 0.035), 0.36),
    ("Full helmet R=120 mm, 70 deg, EEG holes", lambda: cap_points(0.120, 70, 0.035), 0.40),
    ("Hemisphere R=150 mm, 90 deg, EEG holes", lambda: cap_points(0.150, 90, 0.035), 0.45),
]

rows, profiles = [], []
for name, build, T in designs:
    pts, dA, n_holes, area = build()
    target = np.zeros(3)
    g0 = field(pts, dA, target, target[None])[0]
    # steering: move the target 15 mm sideways and 15 mm deeper/shallower
    g_side = field(pts, dA, np.array([0.015, 0, 0]), np.array([[0.015, 0, 0]]))[0]
    g_axial = field(pts, dA, np.array([0, 0, 0.015]), np.array([[0, 0, 0.015]]))[0]
    # focal size (-6 dB) along x and z
    s = np.linspace(-0.02, 0.02, 161)
    px = field(pts, dA, target, np.c_[s, 0 * s, 0 * s]) / g0
    pz = field(pts, dA, target, np.c_[0 * s, 0 * s, s]) / g0
    wx = np.ptp(s[px >= 0.5]) * 1e3; wz = np.ptp(s[pz >= 0.5]) * 1e3
    p_s = P_THRESH / (T * g0); p_s_nd = P_NANODROP / (T * g0)
    rows.append(dict(design=name, active_area_cm2=round(len(pts) * dA * 1e4, 1), eeg_holes=n_holes,
                     focal_gain=round(g0, 1), gain_steer_side15mm=round(g_side / g0, 2),
                     gain_steer_axial15mm=round(g_axial / g0, 2), skull_T=T,
                     surface_MPa_needed_26MPa=round(p_s, 2), surface_MPa_needed_nanodroplet=round(p_s_nd, 2),
                     free_field_focus_MPa_needed=round(P_THRESH / T, 1),
                     focus_width_mm=round(wx, 1), focus_length_mm=round(wz, 1)))
    profiles.append((name, s, px, pz))
    print(rows[-1])

with open(OUT / "A01_helmet_designs.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)

fig, ax = plt.subplots(1, 2, figsize=(12, 4.5), dpi=150)
names = [r["design"].split(" (")[0].split(",")[0] for r in rows]
ps = [r["surface_MPa_needed_26MPa"] for r in rows]
cols = ["#d1564a" if p > 1.5 else "#4a9d5b" for p in ps]
ax[0].barh(names, ps, color=cols); ax[0].invert_yaxis(); ax[0].set_xscale("log")
for i, p in enumerate(ps):
    ax[0].text(p * 1.1, i, f"{p:.2g} MPa", va="center")
ax[0].axvline(1.5, ls="--", c="gray"); ax[0].text(1.55, len(ps) - 0.6, "rough element limit\n(estimate, check)", fontsize=8, color="gray")
ax[0].set_xlim(0.1, 10); ax[0].set_xticks([0.1, 0.3, 1, 3, 10]); ax[0].set_xticklabels(["0.1", "0.3", "1", "3", "10"]); ax[0].minorticks_off()
ax[0].set_xlabel("Pressure each element must make at its face (MPa)")
ax[0].set_title("To reach 26 MPa in the brain behind the skull", fontsize=10)
for (n, s, px, pz) in profiles:
    ax[1].plot(s * 1e3, pz, label=n.split(" (")[0].split(",")[0])
ax[1].set_xlabel("Distance along beam from target (mm)"); ax[1].set_ylabel("Pressure / peak")
ax[1].set_title("Focus length: bigger helmet = tighter, safer focus", fontsize=10); ax[1].legend(fontsize=8)
plt.tight_layout(); plt.savefig(OUT / "A01_helmet_designs.png")
