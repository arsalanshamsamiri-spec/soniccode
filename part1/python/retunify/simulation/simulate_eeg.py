"""
Synthetic-EEG simulation layered on top of the measured biomarkers.
--------------------------------------------------------------------
For each of the 50 real participants and each condition we take their MEASURED relaxation composite (from HR, respiration,
emotion) as the latent state z, and generate 19-channel scalp EEG whose alpha / theta / beta generators are scaled by the
model's Stage-D couplings. We then analyse the synthetic EEG exactly as a real recording would be analysed
(Welch PSD, band powers, individual alpha frequency, Fz–Pz alpha coherence) and run the paired statistics.
NOTHING HERE IS MEASURED EEG. The output answers: "if the model is right, what would an EEG study see, and how many
participants would it need?"
"""
import sys, os, json
import numpy as np, pandas as pd
from scipy import signal, stats
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "model")); sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "analysis"))
from tuning_eeg_model import P
from style import setup, C432, C440, C3, GRAY
import matplotlib.pyplot as plt
setup()
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
summ = json.load(open(f"{ROOT}/analysis/summary.json")); P.z_obs_432 = summ["composite"]["relax_diff"]

FS, DUR = 250, 120                     # Hz, seconds per condition per participant
CH = ["Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "T7", "C3", "Cz", "C4", "T8", "P7", "P3", "Pz", "P4", "P8", "O1", "O2"]
# source-to-channel gain maps (0..1): posterior alpha, frontal-midline theta, central beta
G_ALPHA = np.array([.15, .15, .2, .3, .35, .3, .2, .35, .45, .5, .45, .35, .7, .8, .9, .8, .7, 1.0, 1.0])
G_THETA = np.array([.6, .6, .5, .8, 1.0, .8, .5, .3, .6, .8, .6, .3, .2, .3, .4, .3, .2, .15, .15])
G_BETA = np.array([.3, .3, .4, .6, .7, .6, .4, .5, 1.0, .9, 1.0, .5, .4, .6, .6, .6, .4, .3, .3])
BANDS = {"theta": (4, 8), "alpha": (8, 13), "beta": (13, 30)}

def pink(n, rng):
    f = np.fft.rfftfreq(n); s = np.where(f == 0, 0, 1 / np.sqrt(np.maximum(f, 1e-6)))
    x = np.fft.irfft(s * np.exp(2j * np.pi * rng.random(len(f))), n); return x / x.std()

def narrowband(n, f0, bw, rng):
    """Random-phase oscillation with centre f0 and bandwidth bw (amplitude-modulated, as real EEG rhythms are)."""
    x = rng.normal(size=n); b, a = signal.butter(2, [max(0.5, f0 - bw / 2), f0 + bw / 2], btype="band", fs=FS)
    y = signal.filtfilt(b, a, x); return y / y.std()

SESSION_SD = 0.18   # day-to-day log-amplitude jitter of each rhythm that has nothing to do with tuning (realistic test–retest noise)

def make_eeg(z, iaf, rng, amp_alpha, amp_theta, amp_beta, jitter=True):
    """19 x N synthetic EEG (µV). Band amplitudes scale as exp(beta_b * z / 2) so band POWER scales as exp(beta_b * z).
    Each recording also gets independent session-to-session jitter of every rhythm (SESSION_SD) and a jittered IAF."""
    n = FS * DUR
    ba, bt, bb = P.beta["alpha"][0], P.beta["theta"][0], P.beta["beta"][0]
    j = rng.normal(0, SESSION_SD, 3) if jitter else np.zeros(3)
    alpha = narrowband(n, iaf + P.eta_iaf[0] * z + rng.normal(0, 0.25), 2.0, rng) * amp_alpha * np.exp(ba * z / 2 + j[0])
    theta = narrowband(n, 6.0, 2.0, rng) * amp_theta * np.exp(bt * z / 2 + j[1])
    beta = narrowband(n, 20.0, 8.0, rng) * amp_beta * np.exp(bb * z / 2 + j[2])
    eeg = np.outer(G_ALPHA, alpha) + np.outer(G_THETA, theta) + np.outer(G_BETA, beta)
    for c in range(len(CH)):                                    # independent 1/f background + a small shared alpha-independent noise
        eeg[c] += 8.0 * pink(n, rng)
    return eeg

def analyse(eeg):
    f, pxx = signal.welch(eeg, fs=FS, nperseg=FS * 4, axis=-1)
    out = {}
    for b, (lo, hi) in BANDS.items():
        m = (f >= lo) & (f < hi); out[b] = np.trapezoid(pxx[:, m], f[m], axis=-1)     # per channel
    oz = [CH.index("O1"), CH.index("O2")]; m = (f >= 7) & (f <= 14)
    spec = pxx[oz].mean(0); out["iaf"] = float(f[m][np.argmax(spec[m] / (1 / f[m]))])  # 1/f-corrected peak
    fc, coh = signal.coherence(eeg[CH.index("Fz")], eeg[CH.index("Pz")], fs=FS, nperseg=FS * 2)
    out["coh_alpha"] = float(coh[(fc >= 8) & (fc < 13)].mean())
    out["psd_f"], out["psd_oz"] = f, spec
    return out

def run(seed=2024):
    rng = np.random.default_rng(seed)
    df = pd.read_excel(f"{ROOT}/data/retunify_study_data.xlsx")
    a = df[df.Condition == "432 Hz"].set_index("Participant ID").sort_index(); b = df[df.Condition == "440 Hz"].set_index("Participant ID").sort_index()
    zs = lambda fr, col, sgn: sgn * (fr[col] - df[col].mean()) / df[col].std(ddof=1)
    z432 = (zs(a, "Δ HR", -1) + zs(a, "Δ Resp", -1) + zs(a, "Δ Emotion", 1)) / 3
    z440 = (zs(b, "Δ HR", -1) + zs(b, "Δ Resp", -1) + zs(b, "Δ Emotion", 1)) / 3
    rows = []; psd432 = []; psd440 = []; topo432 = []; topo440 = []
    for pid in a.index:
        iaf = rng.normal(10.0, 0.9); amp_a = rng.lognormal(np.log(12), 0.35); amp_t = rng.lognormal(np.log(5), 0.3); amp_b = rng.lognormal(np.log(3), 0.3)
        res = {}
        for cond, z in [("432", z432[pid]), ("440", z440[pid])]:
            r = analyse(make_eeg(z, iaf, rng, amp_a, amp_t, amp_b)); res[cond] = r
            (psd432 if cond == "432" else psd440).append(r["psd_oz"]); (topo432 if cond == "432" else topo440).append(r["alpha"])
        post = [CH.index(c) for c in ["P3", "Pz", "P4", "O1", "O2"]]; front = [CH.index(c) for c in ["F3", "Fz", "F4"]]
        rows.append(dict(pid=pid, z432=z432[pid], z440=z440[pid],
                         alpha_post_432=res["432"]["alpha"][post].mean(), alpha_post_440=res["440"]["alpha"][post].mean(),
                         theta_front_432=res["432"]["theta"][front].mean(), theta_front_440=res["440"]["theta"][front].mean(),
                         beta_central_432=res["432"]["beta"][[CH.index(c) for c in ["C3", "Cz", "C4"]]].mean(), beta_central_440=res["440"]["beta"][[CH.index(c) for c in ["C3", "Cz", "C4"]]].mean(),
                         iaf_432=res["432"]["iaf"], iaf_440=res["440"]["iaf"], coh_432=res["432"]["coh_alpha"], coh_440=res["440"]["coh_alpha"]))
    sim = pd.DataFrame(rows); sim["alpha_beta_432"] = sim.alpha_post_432 / sim.beta_central_432; sim["alpha_beta_440"] = sim.alpha_post_440 / sim.beta_central_440
    sim.to_csv(f"{ROOT}/simulation/simulated_eeg_metrics.csv", index=False)
    return sim, np.array(psd432), np.array(psd440), res["432"]["psd_f"], np.array(topo432), np.array(topo440), z432, z440

if os.environ.get('RETUNIFY_IMPORT_ONLY'):
    raise SystemExit(0)

sim, psd432, psd440, fpsd, topo432, topo440, z432, z440 = run()

# ---- paired statistics on the simulated metrics (log power for band metrics)
metrics = [("alpha_post", "Posterior alpha power", True), ("theta_front", "Frontal theta power", True), ("beta_central", "Central beta power", True),
           ("alpha_beta", "Alpha/beta ratio", True), ("iaf", "Individual alpha frequency (Hz)", False), ("coh", "Fz–Pz alpha coherence", False)]
out = []
for key, name, logit in metrics:
    x, y = sim[f"{key}_432"].values, sim[f"{key}_440"].values
    if logit: x, y = np.log(x), np.log(y)
    d = x - y; t = stats.ttest_rel(x, y); dz = d.mean() / d.std(ddof=1)
    eff = 100 * (np.exp(d.mean()) - 1) if logit else d.mean()
    out.append(dict(metric=name, mean_432=np.exp(x.mean()) if logit else x.mean(), mean_440=np.exp(y.mean()) if logit else y.mean(),
                    effect=eff, effect_unit="% change" if logit else "absolute", t=t.statistic, p=t.pvalue, cohen_dz=dz, pct_432_higher=100 * (d > 0).mean()))
simres = pd.DataFrame(out); simres.to_csv(f"{ROOT}/simulation/simulated_paired_results.csv", index=False)
print(simres.round(4).to_string())
# correlation between simulated alpha change and measured relaxation change (by construction, should be positive)
dalpha = np.log(sim.alpha_post_432) - np.log(sim.alpha_post_440); dz_meas = z432.values - z440.values
rr = stats.pearsonr(dalpha, dz_meas); print("alpha change vs measured relaxation change r=%.2f p=%.2g" % rr)

# ---- power analysis: N needed for 80% / 90% power given the simulated dz (and for weaker couplings)
from scipy.stats import nct, t as tdist
def power_paired(dz, n, alpha=0.05):
    tc = tdist.ppf(1 - alpha / 2, n - 1); return 1 - nct.cdf(tc, n - 1, dz * np.sqrt(n)) + nct.cdf(-tc, n - 1, dz * np.sqrt(n))
dz_alpha = simres.loc[simres.metric == "Posterior alpha power", "cohen_dz"].item()
Ns = np.arange(6, 81); scen = {"model prior (β_α = 0.22)": dz_alpha, "half as strong (β_α = 0.11)": dz_alpha / 2, "quarter (β_α = 0.055)": dz_alpha / 4}
pw = {k: [power_paired(v, n) for n in Ns] for k, v in scen.items()}
need = {k: int(Ns[np.argmax(np.array(p) >= 0.8)]) if max(p) >= 0.8 else None for k, p in pw.items()}
json.dump(dict(dz_alpha_simulated=dz_alpha, session_jitter_log_sd=SESSION_SD, simulated_results=out, n_for_80pct_power=need, alpha_change_vs_relaxation_r=rr[0], per_participant_seconds=DUR, channels=CH, fs=FS),
          open(f"{ROOT}/simulation/simulation_summary.json", "w"), indent=2, default=float)
print("N for 80% power:", need)

# ---- Figure 6: example traces + group PSD
fig = plt.figure(figsize=(12, 3.8)); gs = fig.add_gridspec(1, 3, width_ratios=[1.3, 1, 1])
ax = fig.add_subplot(gs[0]); rng = np.random.default_rng(5)
pid0 = sim.pid[0]; iaf0 = 10.0
for k, (z, col, lab) in enumerate([(z432[pid0], C432, "432 Hz"), (z440[pid0], C440, "440 Hz")]):
    e = make_eeg(z, iaf0, np.random.default_rng(11), 12, 5, 3, jitter=False)[CH.index("O1"), :FS * 4]
    ax.plot(np.arange(len(e)) / FS, e - 45 * k, color=col, lw=0.9, label=lab)
ax.set_yticks([]); ax.set_xlabel("Time (s)"); ax.set_title(f"Synthetic O1 trace, participant {pid0} (4 s)"); ax.legend(fontsize=8, loc="upper right"); ax.grid(False)
ax = fig.add_subplot(gs[1])
m = (fpsd >= 2) & (fpsd <= 35)
for arr, col, lab in [(psd432, C432, "432 Hz"), (psd440, C440, "440 Hz")]:
    mu = np.exp(np.log(arr[:, m]).mean(0)); lo, hi = np.percentile(arr[:, m], [25, 75], axis=0)
    ax.fill_between(fpsd[m], lo, hi, color=col, alpha=0.15, lw=0); ax.plot(fpsd[m], mu, color=col, label=lab)
ax.set_yscale("log"); ax.set_xlabel("Frequency (Hz)"); ax.set_ylabel("Occipital PSD (µV²/Hz)"); ax.set_title("Group spectrum (geometric mean, IQR)"); ax.legend(fontsize=8)
ax.axvspan(8, 13, color="#e6e5e1", alpha=0.5, lw=0); ax.text(10.5, ax.get_ylim()[1] * 0.6, "alpha", ha="center", fontsize=8, color=GRAY)
ax = fig.add_subplot(gs[2])
ax.scatter(dz_meas, 100 * (np.exp(dalpha) - 1), color=C432, s=24)
mfit, cfit = np.polyfit(dz_meas, 100 * (np.exp(dalpha) - 1), 1); xs = np.linspace(dz_meas.min(), dz_meas.max(), 5); ax.plot(xs, mfit * xs + cfit, color=C440)
ax.set_xlabel("Measured relaxation gain, 432 − 440 (composite z)"); ax.set_ylabel("Simulated alpha-power gain (%)"); ax.set_title(f"EEG layered on the biomarkers (r = {rr[0]:.2f})")
fig.savefig(f"{ROOT}/figures/fig6_simulated_spectra.png"); plt.close(fig)

# ---- Figure 7: topographic maps (alpha power per condition and % change)
try:
    import mne
    info = mne.create_info(CH, FS, "eeg"); info.set_montage("standard_1020", on_missing="ignore") if False else info.set_montage("standard_1020")
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.4))
    vmax = max(topo432.mean(0).max(), topo440.mean(0).max())
    for ax, dat, ttl in [(axes[0], topo432.mean(0), "Alpha power, 432 Hz (µV²)"), (axes[1], topo440.mean(0), "Alpha power, 440 Hz (µV²)")]:
        im, _ = mne.viz.plot_topomap(dat, info, axes=ax, show=False, vlim=(0, vmax), cmap="Blues", contours=4, sensors=True); ax.set_title(ttl, fontsize=10)
    plt.colorbar(im, ax=axes[:2], shrink=0.7, pad=0.02)
    pct = 100 * (np.exp(np.log(topo432).mean(0) - np.log(topo440).mean(0)) - 1); lim = np.abs(pct).max()
    im, _ = mne.viz.plot_topomap(pct, info, axes=axes[2], show=False, vlim=(-lim, lim), cmap="RdBu_r", contours=4, sensors=True)
    axes[2].set_title("Alpha change, 432 vs 440 (%)", fontsize=10); plt.colorbar(im, ax=axes[2], shrink=0.7, pad=0.02)
    fig.suptitle("Simulated scalp alpha topography (N = 50 virtual recordings, 19-channel 10–20)", fontsize=11, fontweight="semibold")
    fig.savefig(f"{ROOT}/figures/fig7_topomaps.png"); plt.close(fig); print("topomap ok")
except Exception as e:
    print("topomap failed:", e)

# ---- Figure 8: power curve
fig, ax = plt.subplots(figsize=(5.6, 3.6))
for (k, p), col in zip(pw.items(), [C432, C440, C3]):
    ax.plot(Ns, p, color=col, label=k)
ax.axhline(0.8, color="#c3c2b7", lw=1, ls="--"); ax.text(78, 0.815, "80% power", ha="right", fontsize=8, color=GRAY)
ax.set_xlabel("Participants (within-subjects)"); ax.set_ylabel("Power to detect the 432 vs 440 alpha difference"); ax.set_ylim(0, 1.02); ax.legend(fontsize=8, loc="lower right")
ax.set_title("How many people an EEG follow-up needs")
fig.savefig(f"{ROOT}/figures/fig8_power_curve.png"); plt.close(fig)
print("simulation done")
