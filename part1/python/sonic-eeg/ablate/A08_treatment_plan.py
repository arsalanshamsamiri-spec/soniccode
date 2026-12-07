"""
SONIC-EEG Ablate A08: treatment plan, time and skull heating.

How long does it take to destroy a 3 cm tumour plus a 5 mm margin, and does the skull
stay cool? Steps:
  1. Lesion per shot: the region where the focus (helmet Rayleigh field, scaled so the
     peak is OVERDRIVE x 26 MPa) is above 26 MPa.
  2. Raster: spots on a grid spaced at SPACING_FRAC of the lesion size, covering the
     tumour + margin. Count spots.
  3. Pulses per spot (10 / 50 / 100) and total pulse rate (100-5000 Hz) -> treatment time.
  4. Skull heating: average intensity at the skull from the element pressure needed
     (26 / (T x G)), concentrated by the shell-to-skull area ratio, absorbed in bone
     (2 alpha I), then a lumped bioheat model with a time constant. Also CEM43 dose.
     Keep the rise under the limit (default 2 C; ITRUSST level for stimulation, used here
     as a conservative target) and find the fastest safe plan.

Run:   python A08_treatment_plan.py                 (uses A02 transmission if available, else 0.40)
       python A08_treatment_plan.py --T 0.3 --overdrive 1.3
Saves: results/A08_treatment_plan.csv, figures/A08_treatment_plan.png
"""
import argparse, csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import ablate_common as A
_trap = getattr(np, "trapezoid", None) or np.trapz

ap = argparse.ArgumentParser()
ap.add_argument("--T", type=float, default=None, help="skull transmission (default: A02 result or 0.40)")
ap.add_argument("--overdrive", type=float, default=1.2, help="peak pressure / threshold")
ap.add_argument("--spacing-frac", type=float, default=0.7)
ap.add_argument("--skull-dist", type=float, default=40.0, help="mm from focus to skull along the axis")
ap.add_argument("--dT-limit", type=float, default=2.0)
ap.add_argument("--tau", type=float, default=90.0, help="s, skull thermal time constant (perfusion+conduction), estimate")
ap.add_argument("--nanodroplet", action="store_true")
args = ap.parse_args()

T = args.T
a02 = A.RES / "A02_full_helmet_3d.csv"
if T is None and a02.exists():
    for r in csv.DictReader(open(a02)):
        if r["method"] == "time_reversal":
            T = float(r["transmission_T"])
T = T or 0.40
thr = A.P_NANODROP_MPA if args.nanodroplet else A.P_INTRINSIC_MPA

pos, _ = A.helmet_layout(np.array([0, 0, 1.0]))
G = abs(A.rayleigh_field(pos, A.EL_D_MM, np.zeros(3), np.zeros((1, 3)))[0])
p_el = thr * args.overdrive / (T * G)                      # MPa at each element face
print(f"T={T:.3f}, G={G:.1f}, element pressure {p_el:.3f} MPa for {args.overdrive} x {thr} MPa")

# lesion per shot from the focal field
h = 0.25
ax_ = np.arange(-6, 6 + h, h); az_ = np.arange(-12, 12 + h, h)
Xp, Zp = np.meshgrid(ax_, az_, indexing="ij")
f = np.abs(A.rayleigh_field(pos, A.EL_D_MM, np.zeros(3), np.c_[Xp.ravel(), 0 * Xp.ravel(), -Zp.ravel()], sub=2))
f = (f / f.max()).reshape(Xp.shape) * args.overdrive * thr
above = f >= thr
lw = np.ptp(ax_[above.any(1)]) + h; ll = np.ptp(az_[above.any(0)]) + h
sx, sz = args.spacing_frac * lw, args.spacing_frac * ll
R = A.TUMOR_D_MM / 2 + A.MARGIN_MM
vol = 4 / 3 * np.pi * R ** 3
n_spots = int(np.ceil(vol / (sx * sx * sz)))
print(f"lesion per shot {lw:.2f} x {ll:.2f} mm -> spacing {sx:.2f} x {sz:.2f} mm -> {n_spots} spots for {vol/1000:.1f} cm3")

# heating
rho_c = 1000 * 1500.0
pulse_s = A.PULSE_CYCLES / A.F0
I_el_pulse = (p_el * 1e6) ** 2 / (2 * rho_c)               # W/m^2 during a pulse at the element face
conc = (A.SHELL_R_MM / args.skull_dist) ** 2               # cap area / skull patch area the beam crosses
alpha_bone = 8.0 * (A.F0 / 1e6) ** 1.5 * 100 / 8.686      # Np/m from 8 dB/(MHz^1.5 cm)
rho_cp_bone = 1850 * 1300.0

rows = []
for ppspot in (10, 50, 100):
    for rate in (100, 200, 500, 1000, 2000, 5000):
        duty = pulse_s * rate
        I_skull = I_el_pulse * conc * duty                 # W/m^2 average at the skull
        q = 2 * alpha_bone * I_skull                        # W/m^3
        dT_inf = q * args.tau / rho_cp_bone                 # steady rise (lumped)
        t_treat = n_spots * ppspot / rate
        tt = np.linspace(0, t_treat, 400)
        dT = dT_inf * (1 - np.exp(-tt / args.tau))
        Tk = 37 + dT
        cem = _trap(np.where(Tk < 43, 0.25, 0.5) ** (43 - Tk) / 60, tt) if t_treat > 0 else 0.0
        rows.append(dict(pulses_per_spot=ppspot, total_pulse_rate_Hz=rate, duty_pct=round(duty * 100, 3),
                         treatment_min=round(t_treat / 60, 1), skull_avg_intensity_W_cm2=round(I_skull / 1e4, 4),
                         skull_dT_max_C=round(dT.max(), 2), skull_CEM43_min=round(cem, 4),
                         safe=dT.max() <= args.dT_limit, element_MPa=round(p_el, 3), T=T, G=round(G, 1),
                         lesion_w_mm=round(lw, 2), lesion_l_mm=round(ll, 2), n_spots=n_spots,
                         threshold_MPa=thr))
A.write_csv(A.RES / "A08_treatment_plan.csv", rows)
for ppspot in (10, 50, 100):
    ok = [r for r in rows if r["pulses_per_spot"] == ppspot and r["safe"]]
    if ok:
        b = min(ok, key=lambda r: r["treatment_min"])
        print(f"{ppspot} pulses/spot: fastest safe {b['treatment_min']} min at {b['total_pulse_rate_Hz']} Hz (skull +{b['skull_dT_max_C']} C)")
    else:
        print(f"{ppspot} pulses/spot: no safe rate in the list")

fig, axs = plt.subplots(1, 2, figsize=(12, 4.2))
for ppspot, c in zip((10, 50, 100), ("#4a9d5b", "#4a7bd1", "#d1564a")):
    rr = [r for r in rows if r["pulses_per_spot"] == ppspot]
    axs[0].plot([r["total_pulse_rate_Hz"] for r in rr], [r["treatment_min"] for r in rr], "o-", c=c, label=f"{ppspot} pulses/spot")
    axs[1].plot([r["total_pulse_rate_Hz"] for r in rr], [r["skull_dT_max_C"] for r in rr], "o-", c=c)
axs[0].set_xscale("log"); axs[0].set_yscale("log"); axs[0].set_xlabel("total pulse rate (Hz)"); axs[0].set_ylabel("treatment time (min)"); axs[0].legend()
axs[1].set_xscale("log"); axs[1].axhline(args.dT_limit, ls="--", c="k"); axs[1].set_xlabel("total pulse rate (Hz)"); axs[1].set_ylabel("skull temperature rise (C)")
fig.suptitle(f"A08 plan: {n_spots} spots, lesion {lw:.1f} x {ll:.1f} mm per shot, elements at {p_el:.2f} MPa")
fig.tight_layout(); fig.savefig(A.FIG / "A08_treatment_plan.png", dpi=140); plt.close(fig)
