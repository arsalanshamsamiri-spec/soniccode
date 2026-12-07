"""
SONIC-EEG: turn the Day 4 sweep (results/day4_sweep.csv) into equations,
prediction models and charts.

Saves (in results/):
  day4_equations.csv        every fitted equation, its variables and fit quality
  day4_predictions.csv      each run: simulated vs predicted pressure at target
  day4_summary_charts.png   pressure at target vs thickness / frequency / depth, and time-reversal gain
  day4_focus_charts.png     focus size vs frequency, and where naive focusing really lands
  day4_model_check.png      predicted vs simulated pressure for the prediction model

Run:  python 05_analyze_day4.py
"""
from pathlib import Path
import csv
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
d = pd.read_csv(RES / "day4_sweep.csv").drop_duplicates(subset=["run", "method"])
d["f_MHz"] = d.frequency_kHz / 1000
d["P"] = d.pressure_at_target_pct_of_water

BLUE, ORANGE, GRAY, INK, INK2 = "#2a78d6", "#eb6834", "#8a8984", "#0b0b0b", "#52514e"
COL = {"time_reversal": BLUE, "naive": ORANGE, "water": GRAY}
NAME = {"time_reversal": "time reversal", "naive": "naive delays", "water": "water only"}
STYLE = {"bumpy": dict(ls="-", marker="o"), "flat": dict(ls="--", marker="s")}
plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#c9c8c2", "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": "#ecebe6",
                     "grid.linewidth": 0.8, "lines.linewidth": 2, "lines.markersize": 6})

equations = []


def r2(y, p):
    return 1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()


def lsq(X, y):
    cf = np.linalg.lstsq(X, y, rcond=None)[0]
    return cf, X @ cf


def sel(method, shape=None, f=500, th=7.0, depth=45.0, vary=None):
    q = d[d.method == method]
    if shape: q = q[q.skull_shape == shape]
    if vary != "f": q = q[q.frequency_kHz == f]
    if vary != "th": q = q[q.skull_thickness_mm == th]
    if vary != "depth": q = q[q.target_depth_mm == depth]
    return q.sort_values({"f": "frequency_kHz", "th": "skull_thickness_mm", "depth": "target_depth_mm"}[vary])


def add(name, formula, variables, r2val, max_err, note):
    equations.append(dict(equation=name, formula=formula, variables=variables,
                          r_squared=round(r2val, 3) if r2val is not None else "",
                          max_error=max_err, notes=note))


# ---------- Model 1: the prediction model for time reversal (all 32 runs) ----------
tr = d[d.method == "time_reversal"].copy()
X = np.vstack([np.ones(len(tr)), tr.f_MHz, tr.skull_thickness_mm, tr.target_depth_mm,
               (tr.skull_shape == "flat").astype(float)]).T
cf_tr, lp = lsq(X, np.log(tr.P.values))
tr["pred"] = np.exp(lp)
err_tr = np.abs(tr.pred / tr.P - 1)
P0, bf, bt, bd, bs = np.exp(cf_tr[0]), cf_tr[1], cf_tr[2], cf_tr[3], np.exp(cf_tr[4])
add("Model 1: time-reversal pressure at target (prediction model)",
    f"P_TR = {P0:.1f} * exp({bf:.3f}*f) * exp({bt:.4f}*t) * exp({bd:+.4f}*z) * S   (S = 1 bumpy, {bs:.2f} flat)",
    "P_TR = pressure at target, % of the water-only focus; f = frequency in MHz; t = average skull thickness in mm; "
    "z = target depth below the array in mm; S = skull shape factor",
    r2(tr.P.values, tr.pred.values), f"{err_tr.max()*100:.1f}% (median {np.median(err_tr)*100:.1f}%)",
    "Fitted to all 32 time-reversal runs (log-linear least squares). Valid for 250-1000 kHz, 3-9 mm, 30-60 mm.")

# ---------- Model 2: naive delays (same form) ----------
nv = d[d.method == "naive"].copy()
Xn = np.vstack([np.ones(len(nv)), nv.f_MHz, nv.skull_thickness_mm, nv.target_depth_mm,
                (nv.skull_shape == "flat").astype(float)]).T
cf_nv, lpn = lsq(Xn, np.log(nv.P.values))
nv["pred"] = np.exp(lpn)
err_nv = np.abs(nv.pred / nv.P - 1)
add("Model 2: naive-delay pressure at target (same form, for comparison)",
    f"P_naive = {np.exp(cf_nv[0]):.1f} * exp({cf_nv[1]:.3f}*f) * exp({cf_nv[2]:.4f}*t) * exp({cf_nv[3]:+.4f}*z) * S   (S = 1 bumpy, {np.exp(cf_nv[4]):.2f} flat)",
    "same variables as Model 1", r2(nv.P.values, nv.pred.values),
    f"{err_nv.max()*100:.0f}% (median {np.median(err_nv)*100:.1f}%)",
    "Poor fit: naive focusing breaks down unpredictably (especially bumpy skull above 500 kHz). That unpredictability is itself a result.")

# ---------- Model 3: frequency (per shape) ----------
freq_fits = {}
for sh in ["bumpy", "flat"]:
    q = sel("time_reversal", sh, vary="f")
    cf, lp = lsq(np.vstack([np.ones(len(q)), q.f_MHz]).T, np.log(q.P.values))
    p = np.exp(lp); freq_fits[sh] = cf
    add(f"Model 3{'a' if sh == 'bumpy' else 'b'}: time reversal vs frequency ({sh} skull, 7 mm, 45 mm deep)",
        f"P_TR = {np.exp(cf[0]):.1f} * exp({cf[1]:.3f}*f)", "f = frequency in MHz; P_TR in % of water",
        r2(q.P.values, p), f"{np.max(np.abs(p/q.P.values-1))*100:.1f}%",
        f"Pressure halves every {np.log(2)/-cf[1]*1000:.0f} kHz. Same decay rate for both shapes.")

# ---------- Model 4: thickness ----------
qb = sel("time_reversal", "bumpy", vary="th")
cf_b, pb = lsq(np.vstack([np.ones(len(qb)), qb.skull_thickness_mm]).T, qb.P.values)
add("Model 4a: time reversal vs thickness (bumpy skull, 500 kHz)",
    f"P_TR = {cf_b[0]:.1f} {cf_b[1]:+.2f}*t", "t = average skull thickness in mm", r2(qb.P.values, pb),
    f"{np.max(np.abs(pb/qb.P.values-1))*100:.1f}%", "About -1.7 percentage points per extra mm of bone.")
qf = sel("time_reversal", "flat", vary="th")
th = qf.skull_thickness_mm.values
best = None
for L in np.arange(2.0, 4.5, 0.01):
    Xo = np.vstack([np.ones_like(th), th, np.cos(2*np.pi*th/L), np.sin(2*np.pi*th/L)]).T
    cf, p = lsq(Xo, qf.P.values)
    if best is None or r2(qf.P.values, p) > best[0]:
        best = (r2(qf.P.values, p), L, cf, p)
r2o, L_osc, cf_o, p_o = best
amp = np.hypot(cf_o[2], cf_o[3]); phase = np.arctan2(-cf_o[3], cf_o[2])
cf_fl, pfl = lsq(np.vstack([np.ones_like(th), th]).T, qf.P.values)
add("Model 4b: time reversal vs thickness (flat skull, 500 kHz): resonance",
    f"P_TR = {cf_o[0]:.1f} {cf_o[1]:+.2f}*t + {amp:.1f}*cos(2*pi*t/{L_osc:.2f} {phase:+.2f})",
    "t = skull thickness in mm; the cosine period (mm) was fitted", r2o,
    f"{np.max(np.abs(p_o/qf.P.values-1))*100:.1f}%",
    f"Fitted period {L_osc:.2f} mm vs theory 2.80 mm (half a wavelength in bone at 500 kHz). "
    f"A straight line alone gives R^2 = {r2(qf.P.values, pfl):.2f}. Caution: 4 parameters, 7 points.")

# ---------- Model 5: where naive focusing really lands ----------
for sh in ["bumpy", "flat"]:
    q = sel("naive", sh, vary="depth")
    cf, p = lsq(np.vstack([np.ones(len(q)), q.target_depth_mm]).T, q.focus_shift_mm.values)
    add(f"Model 5{'a' if sh == 'bumpy' else 'b'}: naive focus shift vs target depth ({sh})",
        f"shift = {cf[0]:.1f} {cf[1]:+.3f}*z", "shift in mm; z = target depth in mm", r2(q.focus_shift_mm.values, p),
        f"{np.max(np.abs(p-q.focus_shift_mm.values)):.1f} mm",
        "Landing depth = target - shift = 12.0 + 0.24*z: aim 10 mm deeper and the peak moves only 2.4 mm. It stays stuck just under the skull." if sh == "bumpy"
        else "Flat skull: the naive focus moves with the target but stays ~10 mm short.")

# ---------- Model 6: focus size vs frequency ----------
size_fits = {}
for meth in ["water", "time_reversal"]:
    q = sel(meth, "bumpy", vary="f")
    for col, lab in ([("focus_length_mm", "length")] if meth == "water" else []) + [("focal_area_main_blob_mm2", "area")]:
        if lab == "length":
            cf, p = lsq((1 / q.f_MHz.values)[:, None], q[col].values); k = cf[0]
            add(f"Model 6: {NAME[meth]} focus length vs frequency (bumpy)", f"L = {k:.1f} / f",
                "L = -6 dB focus length in mm; f in MHz", r2(q[col].values, p),
                f"{np.max(np.abs(p/q[col].values-1))*100:.0f}%", "Higher frequency = shorter, sharper focus (diffraction).")
        else:
            cf, lp = lsq(np.vstack([np.ones(len(q)), np.log(q.f_MHz)]).T, np.log(q[col].values))
            p = np.exp(lp); size_fits[meth] = cf
            add(f"Model 6: {NAME[meth]} focal area vs frequency (bumpy)", f"A = {np.exp(cf[0]):.1f} * f^{cf[1]:.2f}",
                "A = area of the main -6 dB blob in mm^2; f in MHz", r2(q[col].values, p),
                f"{np.max(np.abs(p/q[col].values-1))*100:.0f}%", "Diffraction theory predicts f^-2 (area scales with wavelength squared)." if meth == "water"
                else "Skull distortion keeps the focus larger than in water, and less regular.")

# ---------- equations CSV ----------
with open(RES / "day4_equations.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(equations[0].keys()))
    w.writeheader(); w.writerows(equations)

# ---------- predictions CSV ----------
pred = pd.concat([tr.assign(model="Model 1"), nv.assign(model="Model 2")])
pred = pred[["run", "method", "frequency_kHz", "skull_thickness_mm", "skull_shape", "target_depth_mm", "P", "pred"]]
pred = pred.rename(columns={"P": "simulated_pct_of_water", "pred": "predicted_pct_of_water"})
pred["error_pct"] = ((pred.predicted_pct_of_water / pred.simulated_pct_of_water - 1) * 100).round(1)
pred["predicted_pct_of_water"] = pred.predicted_pct_of_water.round(2)
pred.to_csv(RES / "day4_predictions.csv", index=False)

# ---------- chart 1: pressure at target ----------
fig, axs = plt.subplots(2, 2, figsize=(11, 8.2))
panels = [("th", "skull thickness (mm)", "skull_thickness_mm"), ("f", "frequency (kHz)", "frequency_kHz"),
          ("depth", "target depth (mm)", "target_depth_mm")]
for ax, (vary, xl, col) in zip(axs.flat[:3], panels):
    for meth in ["time_reversal", "naive"]:
        for sh in ["bumpy", "flat"]:
            q = sel(meth, sh, vary=vary)
            ax.plot(q[col], q.P, color=COL[meth], **STYLE[sh], label=f"{NAME[meth]}, {sh} skull")
    ax.set_xlabel(xl); ax.set_ylabel("pressure at target (% of water)"); ax.set_ylim(0, 70)
axs[0, 0].set_title("A. Thicker bone: less pressure (flat skull ripples)", loc="left", fontsize=11, color=INK)
tt = np.linspace(3, 9, 200)
axs[0, 0].plot(tt, cf_o[0] + cf_o[1]*tt + cf_o[2]*np.cos(2*np.pi*tt/L_osc) + cf_o[3]*np.sin(2*np.pi*tt/L_osc),
               color=BLUE, lw=1, ls=":", label=f"resonance fit (period {L_osc:.1f} mm)")
axs[0, 1].set_title("B. Higher frequency: less pressure", loc="left", fontsize=11, color=INK)
ff = np.linspace(0.25, 1.0, 100)
for sh in ["bumpy", "flat"]:
    axs[0, 1].plot(ff*1000, np.exp(freq_fits[sh][0] + freq_fits[sh][1]*ff), color=BLUE, lw=1, ls=":")
axs[1, 0].set_title("C. Target depth barely matters", loc="left", fontsize=11, color=INK)
ax = axs[1, 1]
for sh in ["bumpy", "flat"]:
    a = sel("time_reversal", sh, vary="f"); b = sel("naive", sh, vary="f")
    ax.plot(a.frequency_kHz, a.P.values / b.P.values, color=INK2, **STYLE[sh], label=f"{sh} skull")
ax.axhline(1, color="#c9c8c2", lw=1)
ax.set_title("D. Time-reversal gain over naive", loc="left", fontsize=11, color=INK)
ax.set_xlabel("frequency (kHz)"); ax.set_ylabel("pressure gain (x)")
ax.legend(frameon=False, fontsize=9)
h, l = axs[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=9, bbox_to_anchor=(0.5, -0.04))
fig.suptitle("Day 4: how much ultrasound reaches the target through the skull", x=0.01, ha="left",
             fontsize=13, color=INK)
fig.text(0.01, 0.945, "2D k-Wave, 64-element array; default 500 kHz, 7 mm skull, 45 mm deep. Dotted: fitted equations.",
         fontsize=9, color=INK2)
fig.tight_layout(rect=(0, 0.03, 1, 0.94))
fig.savefig(RES / "day4_summary_charts.png", dpi=150, bbox_inches="tight"); plt.close(fig)

# ---------- chart 2: focus size + naive landing depth ----------
fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
ax = axs[0]
for meth in ["water", "time_reversal"]:
    for sh in (["bumpy"] if meth == "water" else ["bumpy", "flat"]):
        q = sel(meth, sh, vary="f")
        ax.plot(q.frequency_kHz, q.focal_area_main_blob_mm2, color=COL[meth], **STYLE[sh],
                label=NAME[meth] if meth == "water" else f"{NAME[meth]}, {sh} skull")
ax.set_xlabel("frequency (kHz)"); ax.set_ylabel("focal area, main blob (mm²)")
ax.set_title("E. Higher frequency: smaller (sharper) focus", loc="left", fontsize=11, color=INK)
ax.legend(frameon=False, fontsize=9)
ax = axs[1]
for sh in ["bumpy", "flat"]:
    for meth in ["naive", "time_reversal"]:
        q = sel(meth, sh, vary="depth")
        ax.plot(q.target_depth_mm, q.target_depth_mm - q.focus_shift_mm, color=COL[meth], **STYLE[sh],
                label=f"{NAME[meth]}, {sh} skull")
zz = np.array([28, 62]); ax.plot(zz, zz, color="#c9c8c2", lw=1); ax.text(55, 57.5, "on target", color=INK2, fontsize=9)
ax.set_xlabel("target depth (mm)"); ax.set_ylabel("where the peak lands (mm, approx.)")
ax.set_title("F. Naive focusing gets stuck under the skull", loc="left", fontsize=11, color=INK)
ax.legend(frameon=False, fontsize=8.5)
fig.tight_layout()
fig.savefig(RES / "day4_focus_charts.png", dpi=150, bbox_inches="tight"); plt.close(fig)

# ---------- chart 3: model check ----------
fig, ax = plt.subplots(figsize=(5, 4.6))
for sh in ["bumpy", "flat"]:
    q = tr[tr.skull_shape == sh]
    ax.plot(q.P, q.pred, ls="none", marker=STYLE[sh]["marker"], color=BLUE, mfc=BLUE if sh == "bumpy" else "white",
            label=f"{sh} skull")
ax.plot([15, 70], [15, 70], color="#c9c8c2", lw=1)
ax.set_xlabel("simulated pressure at target (% of water)"); ax.set_ylabel("Model 1 prediction (%)")
ax.set_title(f"Model 1 check: R² = {r2(tr.P.values, tr.pred.values):.2f}, median error {np.median(err_tr)*100:.0f}%",
             loc="left", fontsize=10, color=INK)
ax.legend(frameon=False)
fig.tight_layout(); fig.savefig(RES / "day4_model_check.png", dpi=150, bbox_inches="tight"); plt.close(fig)

for e in equations:
    print(f"{e['equation']}\n   {e['formula']}   R2={e['r_squared']}  max err {e['max_error']}")
