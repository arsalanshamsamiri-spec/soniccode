"""Fit/report the model, tabulate predictions across tuning frequencies, and simulate the app's per-person EEG calibration."""
import sys, os, json
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__)); sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "analysis"))
from tuning_eeg_model import *
from style import setup, C432, C440, C3, GRAY
import matplotlib.pyplot as plt
setup()
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
summ = json.load(open(f"{ROOT}/analysis/summary.json"))
P.z_obs_432 = summ["composite"]["relax_diff"]
json.dump(params_dict(P), open(f"{ROOT}/model/model_parameters.json", "w"), indent=2, default=float)

# ---- predictions table
freqs = np.array([415, 420, 425, 428, 432, 436, 440, 444, 448, 450, 455])
z = z_population(freqs); bio = biomarkers(z); eeg = eeg_point(z); mc = eeg_monte_carlo(freqs)
tab = pd.DataFrame({"A4_Hz": freqs, "cents_vs_440": cents(freqs).round(1), "z_relaxation": z})
for k, v in bio.items(): tab[k] = v
tab["alpha_power_pct_median"] = mc["alpha"][50]; tab["alpha_power_pct_5"] = mc["alpha"][5]; tab["alpha_power_pct_95"] = mc["alpha"][95]
tab["theta_power_pct_median"] = mc["theta"][50]; tab["beta_power_pct_median"] = mc["beta"][50]
tab["alpha_beta_ratio_change"] = eeg["alpha_beta_ratio_change"]; tab["iaf_shift_hz"] = eeg["iaf_shift_hz"]; tab["alpha_coherence_shift"] = eeg["alpha_coherence_shift"]
tab.round(3).to_csv(f"{ROOT}/model/predictions_by_frequency.csv", index=False)
print(tab.round(2).to_string())

# ---- Figure 4: model curves (relaxation state, biomarkers, EEG bands vs tuning)
fgrid = np.linspace(410, 460, 201); zg = z_population(fgrid); mcg = eeg_monte_carlo(fgrid, n=6000)
fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
ax = axes[0]
ax.plot(fgrid, zg, color=C432, label="M1 population (fitted κ, assumed c0 = 50 ¢)")
ax.plot(fgrid, P.slope_linear * -cents(fgrid) * 0 + -P.slope_linear * cents(fgrid), color=GRAY, ls="--", lw=1.4, label="linear small-shift approximation")
ax.scatter([432, 440], [P.z_obs_432, 0], color=[C432, C440], s=60, zorder=5)
ax.annotate("measured (432 vs 440)", (432, P.z_obs_432), xytext=(441, 0.9), fontsize=8.5, color=GRAY, arrowprops=dict(arrowstyle="-", color="#c3c2b7"))
ax.set_xlabel("A4 tuning (Hz)"); ax.set_ylabel("Relaxation shift z (composite SD units)"); ax.set_title("Stage B: tuning → relaxation state"); ax.legend(fontsize=7.5, loc="upper right")
ax = axes[1]
b = biomarkers(zg)
ax.plot(fgrid, b["dHR_bpm"], color=C432, label="Δ heart rate (bpm)"); ax.plot(fgrid, b["dResp_per_min"], color=C440, label="Δ resp. rate (/min)"); ax.plot(fgrid, b["dEmotion_likert"], color=C3, label="Δ emotion (Likert)")
ax.axhline(0, color="#c3c2b7", lw=1); ax.set_xlabel("A4 tuning (Hz)"); ax.set_ylabel("Predicted change vs 440 Hz"); ax.set_title("Stage C: biomarkers (fitted loadings)"); ax.legend(fontsize=7.5)
ax = axes[2]
for bname, col in [("alpha", C432), ("beta", C440), ("theta", C3)]:
    ax.fill_between(fgrid, mcg[bname][5], mcg[bname][95], color=col, alpha=0.15, lw=0)
    ax.plot(fgrid, mcg[bname][50], color=col, label=f"{bname} power")
ax.axhline(0, color="#c3c2b7", lw=1); ax.set_xlabel("A4 tuning (Hz)"); ax.set_ylabel("Predicted band-power change vs 440 Hz (%)"); ax.set_title("Stage D: EEG prediction (prior, 90% band)"); ax.legend(fontsize=7.5)
for ax in axes: ax.axvline(440, color="#c3c2b7", lw=1, ls=":"); ax.axvline(432, color="#c3c2b7", lw=1, ls=":")
fig.savefig(f"{ROOT}/figures/fig4_model_curves.png"); plt.close(fig)

# ---- Figure 5: app calibration simulation (M2 individuals)
rng = np.random.default_rng(7); n_users, T = 300, 12
f_cand = np.arange(415, 451, 1.0)
regret = np.zeros((n_users, T)); hit3 = np.zeros((n_users, T)); regret_fixed432 = np.zeros(n_users); regret_fixed440 = np.zeros(n_users)
examples = []
for u in range(n_users):
    mu_i = rng.normal(P.mu_mean, P.mu_sd); A_i = max(0.05, rng.normal(P.A_mean, P.A_sd)); G0 = rng.normal(0.1, 0.1)
    true = G0 + z_individual(f_cand, mu_i, A_i); f_star = f_cand[np.argmax(true)]; best = true.max()
    regret_fixed432[u] = best - true[f_cand == 432][0]; regret_fixed440[u] = best - true[f_cand == 440][0]
    cal = Calibrator(seed=u)
    for t in range(T):
        f_t = 432.0 if t == 0 else (440.0 if t == 1 else cal.next_frequency())        # first two sessions: the two study frequencies
        y_t = G0 + z_individual(f_t, mu_i, A_i) + rng.normal(0, cal.sigma_y)
        cal.update(f_t, y_t)
        f_hat, _ = cal.recommend()
        regret[u, t] = best - true[f_cand == f_hat][0]; hit3[u, t] = abs(f_hat - f_star) <= 3
    if u < 3: examples.append((f_cand, true, cal.history, f_star, cal.recommend()))
calib = dict(sessions=list(range(1, T + 1)), mean_regret_log_alpha=regret.mean(0).tolist(), pct_within_3Hz=(100 * hit3.mean(0)).tolist(),
             mean_regret_fixed_432=float(regret_fixed432.mean()), mean_regret_fixed_440=float(regret_fixed440.mean()))
json.dump(calib, open(f"{ROOT}/model/calibration_simulation.json", "w"), indent=2)
print(json.dumps(calib, indent=1))
fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
ax = axes[0]
fc, true, hist, fs, (fh, pm) = examples[0]
ax.plot(fc, 100 * (np.exp(true) - 1), color=C432, label="true individual curve (hidden)")
ax.plot(fc, 100 * (np.exp(pm) - 1), color=C3, ls="--", label="posterior mean after 12 sessions")
hf = [h[0] for h in hist]; hy = [100 * (np.exp(h[1]) - 1) for h in hist]
ax.scatter(hf, hy, color=C440, s=28, zorder=5, label="EEG readings (noisy)")
for k, (x, y) in enumerate(zip(hf, hy)): ax.annotate(str(k + 1), (x, y), xytext=(3, 3), textcoords="offset points", fontsize=7, color=GRAY)
ax.axvline(fs, color=C432, lw=1, ls=":"); ax.axvline(fh, color=C3, lw=1, ls=":")
ax.set_xlabel("A4 tuning tried (Hz)"); ax.set_ylabel("Alpha power vs silence (%)"); ax.set_title("One simulated listener"); ax.legend(fontsize=7.5)
ax = axes[1]
ax.plot(calib["sessions"], calib["mean_regret_log_alpha"], color=C432, marker="o", ms=5, label="adaptive (Retunify calibration)")
ax.axhline(calib["mean_regret_fixed_432"], color=C440, ls="--", label="everyone at 432 Hz"); ax.axhline(calib["mean_regret_fixed_440"], color=GRAY, ls="--", label="everyone at 440 Hz")
ax.set_xlabel("Calibration session"); ax.set_ylabel("Lost alpha gain vs personal optimum (log units)"); ax.set_title(f"Mean regret, {n_users} simulated listeners"); ax.legend(fontsize=7.5, loc="center right"); ax.set_ylim(0, 0.2)
ax = axes[2]
ax.plot(calib["sessions"], calib["pct_within_3Hz"], color=C432, marker="o", ms=5)
ax.set_xlabel("Calibration session"); ax.set_ylabel("% listeners within ±3 Hz of their optimum"); ax.set_title("Convergence of the recommendation"); ax.set_ylim(0, 100)
fig.savefig(f"{ROOT}/figures/fig5_app_calibration.png"); plt.close(fig)
print("model figures written")
