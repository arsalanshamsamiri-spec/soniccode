"""
SONIC-EEG Day 8b: how to cut the recording time from ~1.5 hours to under 30 minutes.

Day 8 (script 09) found that detecting the 10 Hz wave at Oz takes ~1.46 h at the
pressure limit, using ONE electrode pair. This script stacks the levers that can
shorten it, using the real per-electrode signal from the Day 7 runs.

THE MATH
--------
Recording time (Day 8, eq. 4), generalised to many electrodes:

    T = 2 * SNR_target^2 / ( a^T  Sigma^-1  a )                        (1)

a      = AE signal at every electrode, referenced to one reference electrode [V]
Sigma  = noise covariance density between channels [V^2/Hz]
For one channel this is the Day 8 formula T = 2 (SNR e_n / a)^2.

Every channel shares the SAME reference electrode, so the reference's thermal
noise is common to all of them:

    Sigma = (4kT R + e_amp^2 + e_other^2) * I  +  4kT R * 1 1^T           (2)

The best weights are w = Sigma^-1 a (the matched filter). With equal, independent
noise this is the sqrt(N) rule: N equally strong channels -> SNR x sqrt(N) -> T / N.
Real channels are not equally strong, so the gain is smaller. Eq (1) gives the true gain.

SSVEP harmonics: a flicker at 10 Hz also drives 20 and 30 Hz. If their amplitudes
are h2 and h3 times the fundamental, combining them multiplies a^T Sigma^-1 a by
(1 + h2^2 + h3^2).                                                         (3)

Frequency-coded parallel spots: M arrays at carriers f0, f0+df, f0+2df ...,
each focused on a different spot. Each spot's signal sits around its own carrier,
so one recording separates all M (if df >> the brain bandwidth). The time to scan
N_spots spots drops from N_spots * T to ceil(N_spots / M) * T.                 (4)
Heating adds up over the M beams; that is the price.

Pressure limit. MI <= 1.9 means P <= 1.9 sqrt(f_MHz) MPa in situ. Two readings:
  "brain":  the peak in brain tissue (CSF, grey/white matter, blood) must stay under it
            (how transcranial guidelines usually apply MI; CHECK the ITRUSST wording)
  "strict": the peak in ANY soft tissue, including the scalp under the array, must stay under it.

Run:   ./run.sh 10_time_reduction.py
Needs: 08_acoustoelectric_signal.py, 07_ernie_skull_focus.py, ae_signal/*_pressure.npz (from Day 7)
Saves: results/day8b_levers.csv, results/day8b_runs.csv, results/day8b_time_reduction.png
"""
from pathlib import Path
import csv, importlib.util, math
import numpy as np
import matplotlib, matplotlib.ticker
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne

# ================= SETTINGS =================
SNR_TARGET = 3.0
MI_MAX = 1.9
T_BODY = 310.0
BASE_R, BASE_EAMP = 1000.0, 2.0e-9          # Day 8 electrodes / amplifier
GOOD_R, GOOD_EAMP = 300.0, 1.0e-9           # better electrodes (bigger contacts, good gel) + 1 nV/rtHz amp
E_OTHER = math.hypot(0.106e-9, 0.03e-9)     # ADC + residual phase noise per channel (Day 8)
REFERENCE = "Fpz"                           # common reference, far from the back of the head
H2, H3 = 0.5, 0.3                           # SSVEP 2nd/3rd harmonic relative amplitude (PLACEHOLDER: cite a value)
N_ARRAYS = 4                                # frequency-coded parallel spots
GRID_SPOTS = 25                             # e.g. a 5 x 5 scan around the source
BASE_RUN = "ernie_f0500kHz_z140_ang00"
TILT_RUN = "ernie_f0500kHz_z125_ang25"
# ===========================================
kB = 1.380649e-23
HERE = Path(__file__).resolve().parent
RES = HERE / "results"; RES.mkdir(exist_ok=True)
_s = importlib.util.spec_from_file_location("day7", HERE / "08_acoustoelectric_signal.py")
d7 = importlib.util.module_from_spec(_s); _s.loader.exec_module(d7)
BRAIN_LABELS = [1, 2, 3, 9]
SOFT_LABELS = [1, 2, 3, 5, 6, 9, 10]


def channel_signals(name):
    """Per-electrode AE amplitude [V] (time reversal) at the Day 7 water peak, and pressures."""
    d = np.load(d7.OUT / f"{name}_pressure.npz")
    scale = d7.P_FREE_MPA * 1e6 / d["pW"].max()
    P2 = d["pB"] * scale
    tr, tc = d["target"]
    Pk, _ = d7.voxel_pressure(P2, (tr, tc))
    V = d7.K * (d7.G @ (Pk * d7.q))
    lab = d["label"]
    p_brain = P2[np.isin(lab, BRAIN_LABELS)].max()
    p_soft = P2[np.isin(lab, SOFT_LABELS)].max()
    return V, P2[tr, tc], p_brain, p_soft


def sigma(n, R, eamp):
    th = 4 * kB * T_BODY * R
    return (th + eamp**2 + E_OTHER**2) * np.eye(n) + th * np.ones((n, n))


def time_h(a, S, harmonics=False):
    q = float(a @ np.linalg.solve(S, a))
    if harmonics:
        q *= 1 + H2**2 + H3**2
    return 2 * SNR_TARGET**2 / q / 3600


names = d7.ch_names
iref = names.index(REFERENCE)
keep = [i for i in range(len(names)) if i != iref]
OZ = names.index("Oz")

rows_runs, cache = [], {}
for F0, z, ang, allc in d7.day6.RUNS:
    name = d7.day6.run_name(F0, z, ang, allc)
    if not (d7.OUT / f"{name}_pressure.npz").exists():
        continue
    V, p_src, p_brain, p_soft = channel_signals(name)
    p_mi = MI_MAX * math.sqrt(F0 / 1e6) * 1e6
    a_all = V[keep] - V[iref]
    a_oz = np.array([V[OZ] - V[iref]])
    out = dict(run=name, P_source_MPa=round(p_src / 1e6, 3), P_brain_max_MPa=round(p_brain / 1e6, 3),
               P_soft_tissue_max_MPa=round(p_soft / 1e6, 3))
    for rule, pk in [("brain", p_brain), ("strict", p_soft)]:
        g = p_mi / pk
        out[f"gain_{rule}"] = round(g, 2)
        out[f"Oz_nV_{rule}"] = round(abs(a_oz[0]) * g * 1e9, 3)
        out[f"T_Oz_h_{rule}"] = round(time_h(a_oz * g, sigma(1, BASE_R, BASE_EAMP)), 3)
        out[f"T_all_good_harm_h_{rule}"] = round(time_h(a_all * g, sigma(len(keep), GOOD_R, GOOD_EAMP), True), 3)
    rows_runs.append(out); cache[name] = (V, p_mi, p_brain, p_soft)
    print(f"{name:<40} P src {p_src/1e6:.3f}  brain max {p_brain/1e6:.3f}  soft max {p_soft/1e6:.3f} MPa | "
          f"Oz alone {out['T_Oz_h_brain']:.2f} h (brain rule), {out['T_Oz_h_strict']:.2f} h (strict)")
with open(RES / "day8b_runs.csv", "w", newline="") as fh:
    wr = csv.DictWriter(fh, fieldnames=list(rows_runs[0].keys())); wr.writeheader(); wr.writerows(rows_runs)
# For one channel, Sigma = 2*4kTR + e_amp^2 + e_other^2 (signal electrode + reference electrode), as in Day 8.


def ladder(rule):
    """Stack the levers one at a time. Returns [(label, hours)]."""
    pick = lambda pk_b, pk_s: pk_b if rule == "brain" else pk_s
    Vb, p_mi, pb, ps = cache[BASE_RUN]
    Vt, p_mi_t, pbt, pst = cache[TILT_RUN]
    gb, gt = p_mi / pick(pb, ps), p_mi_t / pick(pbt, pst)
    oz = lambda V: np.array([V[OZ] - V[iref]])
    al = lambda V: V[keep] - V[iref]
    S1b, S1g = sigma(1, BASE_R, BASE_EAMP), sigma(1, GOOD_R, GOOD_EAMP)
    SNb, SNg = sigma(len(keep), BASE_R, BASE_EAMP), sigma(len(keep), GOOD_R, GOOD_EAMP)
    L = [("Day 8: Oz, z140 straight", time_h(oz(Vb) * gb, S1b)),
         ("+ better electrodes & amp", time_h(oz(Vb) * gb, S1g)),
         ("+ tilt 25 deg (z125)", time_h(oz(Vt) * gt, S1g)),
         ("+ all 61 electrodes", time_h(al(Vt) * gt, SNg)),
         ("+ SSVEP harmonics", time_h(al(Vt) * gt, SNg, True))]
    alone = [("all electrodes only", time_h(al(Vb) * gb, SNb)),
             ("4 parallel tests, sqrt(N) ideal", time_h(oz(Vb) * gb, S1b) / 4)]
    return L, alone, (al(Vt) * gt)


rows = []
for rule in ("brain", "strict"):
    L, alone, a_best = ladder(rule)
    print(f"\nPressure rule: {rule}")
    for lab, h in L + alone:
        print(f"  {lab:<36}{h*60:8.1f} min")
        rows.append(dict(rule=rule, step=lab, minutes=round(h * 60, 2)))
    T1 = L[-1][1]
    img1 = GRID_SPOTS * T1; imgM = math.ceil(GRID_SPOTS / N_ARRAYS) * T1
    print(f"  image of {GRID_SPOTS} spots: {img1:.2f} h with one array, {imgM:.2f} h with {N_ARRAYS} frequency-coded arrays")
    rows.append(dict(rule=rule, step=f"{GRID_SPOTS}-spot image, 1 array", minutes=round(img1 * 60, 1)))
    rows.append(dict(rule=rule, step=f"{GRID_SPOTS}-spot image, {N_ARRAYS} coded arrays", minutes=round(imgM * 60, 1)))
    if rule == "brain":
        best = (L, a_best)
with open(RES / "day8b_levers.csv", "w", newline="") as fh:
    wr = csv.DictWriter(fh, fieldnames=["rule", "step", "minutes"]); wr.writeheader(); wr.writerows(rows)

# effective number of channels, compared with the sqrt(N) ideal
a = best[1]; S = sigma(len(keep), GOOD_R, GOOD_EAMP)
ioz = keep.index(OZ)
gain = float(a @ np.linalg.solve(S, a)) / (a[ioz]**2 / S[0, 0])
print(f"\nAll electrodes vs Oz alone: {gain:.2f}x shorter (the sqrt(N) ideal with 61 equal channels would be 61x)")

# ---------------- Monte Carlo with every lever stacked ----------------
# Same idea as Day 8, but on the tilt run with all electrodes and harmonics.
# Inputs drawn from ranges; the multi-electrode sum uses the real Day 7 channel pattern.
N_MC, rng = 5000, np.random.default_rng(2)
logu = lambda lo, hi, n: np.exp(rng.uniform(np.log(lo), np.log(hi), n))
mc = dict(K_pct_per_MPa=rng.uniform(0.020, 0.050, N_MC), source_nAm=logu(10, 50, N_MC),
          pressure_factor=rng.uniform(0.7, 1.2, N_MC), coverage_factor=rng.uniform(0.5, 1.5, N_MC),
          R_electrode_ohm=logu(150, 1000, N_MC), e_amp_nV=rng.uniform(0.7, 3.0, N_MC),
          h2=rng.uniform(0.2, 0.7, N_MC), h3=rng.uniform(0.1, 0.5, N_MC))
mc_rows = []
for rule in ("brain", "strict"):
    Vt, p_mi_t, pbt, pst = cache[TILT_RUN]
    a0 = (Vt[keep] - Vt[iref]) * p_mi_t / (pbt if rule == "brain" else pst)
    T = np.empty(N_MC)
    for i in range(N_MC):
        amp = (mc["K_pct_per_MPa"][i] / 0.034) * (mc["source_nAm"][i] / 20) * mc["pressure_factor"][i] * mc["coverage_factor"][i]
        S_i = sigma(len(keep), mc["R_electrode_ohm"][i], mc["e_amp_nV"][i] * 1e-9)
        q = amp**2 * float(a0 @ np.linalg.solve(S_i, a0)) * (1 + mc["h2"][i]**2 + mc["h3"][i]**2)
        T[i] = 2 * SNR_TARGET**2 / q / 60                                    # minutes
    pc = np.percentile(T, [5, 50, 95])
    r = dict(rule=rule, p5_min=round(pc[0], 2), median_min=round(pc[1], 2), p95_min=round(pc[2], 2),
             pct_under_1min=round(100 * np.mean(T < 1), 1), pct_under_5min=round(100 * np.mean(T < 5), 1),
             pct_under_30min=round(100 * np.mean(T < 30), 1))
    mc_rows.append(r)
    print(f"Monte Carlo, all levers, {rule} rule: median {pc[1]:.1f} min, 90% range {pc[0]:.1f}-{pc[2]:.1f} min | "
          f"under 5 min: {r['pct_under_5min']}%  under 30 min: {r['pct_under_30min']}%")
with open(RES / "day8b_montecarlo_stacked.csv", "w", newline="") as fh:
    wr = csv.DictWriter(fh, fieldnames=list(mc_rows[0].keys())); wr.writeheader(); wr.writerows(mc_rows)

# ---------------- figure ----------------
fig, ax = plt.subplots(1, 3, figsize=(19, 5))
for k, rule in enumerate(("brain", "strict")):
    L = [r for r in rows if r["rule"] == rule][:5]
    ax[k].barh([r["step"] for r in L][::-1], [r["minutes"] for r in L][::-1], color="#7b7")
    ax[k].axvline(30, color="r", ls="--", lw=1); ax[k].set_xscale("log")
    ax[k].xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    for i, r in enumerate(L[::-1]): ax[k].text(r["minutes"], i, f" {r['minutes']:.0f} min", va="center", fontsize=8)
    ax[k].set_xlabel("recording time for SNR = 3 (minutes)")
    ax[k].set_title(f"pressure limit applied in {'the brain' if rule=='brain' else 'any soft tissue (incl. scalp)'}")
w = np.linalg.solve(S, a); wfull = np.zeros(len(names)); wfull[keep] = w / np.abs(w).max()
im, _ = mne.viz.plot_topomap(wfull, d7.info, axes=ax[2], show=False, cmap="RdBu_r", vlim=(-1, 1))
plt.colorbar(im, ax=ax[2], fraction=0.046, label="relative weight")
ax[2].set_title(f"best electrode weights (ref {REFERENCE}), tilt run")
fig.suptitle("Day 8b: stacking levers to cut the recording time (red line = 30 min)", y=1.02)
fig.tight_layout(); fig.savefig(RES / "day8b_time_reduction.png", dpi=140, bbox_inches="tight"); plt.close(fig)
print("Saved results/day8b_levers.csv, results/day8b_runs.csv, results/day8b_time_reduction.png")
