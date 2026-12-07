"""
Re-analysis of the Retunify 432 Hz vs 440 Hz dataset (N = 50, within-subjects).
Reads data/retunify_study_data.xlsx, writes analysis/*.csv and figures/fig1-3.
Run from the tuning-eeg folder:  python3 analysis/reanalyze.py
"""
import sys, os, json
import numpy as np, pandas as pd
from scipy import stats
sys.path.insert(0, os.path.dirname(__file__))
from style import setup, C432, C440, C3, GRAY
import matplotlib.pyplot as plt
setup()
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
df = pd.read_excel(f"{ROOT}/data/retunify_study_data.xlsx")
a = df[df.Condition == "432 Hz"].set_index("Participant ID").sort_index()
b = df[df.Condition == "440 Hz"].set_index("Participant ID").sort_index()
assert (a.index == b.index).all() and len(a) == 50

# ---- verify derived columns
assert ((df["Word Recall"] + df["Symbol Correct"] + df["Hits"] - df["False Alarms"]) == df["Overall Memory Score"]).all()
for pre, post, d in [("Baseline HR", "Post HR", "Δ HR"), ("Baseline Resp", "Post Resp", "Δ Resp"), ("Baseline Emotion", "Post Emotion", "Δ Emotion")]:
    assert ((df[post] - df[pre]) == df[d]).all()

# ---- paired statistics for every outcome
outcomes = ["Overall Memory Score", "Word Recall", "Symbol Correct", "Hits", "False Alarms",
            "Omissions", "Intrusions", "Symbol Errors", "Misses", "Δ HR", "Δ Resp", "Δ Emotion"]
rows = []
for v in outcomes:
    x, y = a[v].astype(float), b[v].astype(float); d = x - y
    t = stats.ttest_rel(x, y); w = stats.wilcoxon(x, y)
    n = len(d); se = d.std(ddof=1) / np.sqrt(n); ci = stats.t.ppf(0.975, n - 1) * se
    dz = d.mean() / d.std(ddof=1)
    dav = d.mean() / np.sqrt((x.var(ddof=1) + y.var(ddof=1)) / 2)
    rows.append(dict(outcome=v, mean_432=x.mean(), sd_432=x.std(ddof=1), mean_440=y.mean(), sd_440=y.std(ddof=1),
                     mean_diff=d.mean(), ci95_low=d.mean() - ci, ci95_high=d.mean() + ci,
                     t=t.statistic, df=n - 1, p_t=t.pvalue, wilcoxon_W=w.statistic, p_wilcoxon=w.pvalue,
                     cohen_dz=dz, cohen_dav=dav, shapiro_p_diff=stats.shapiro(d).pvalue,
                     pct_432_better=(d > 0).mean() * 100, pct_tie=(d == 0).mean() * 100))
res = pd.DataFrame(rows)
res.to_csv(f"{ROOT}/analysis/paired_results.csv", index=False)

# ---- relaxation composite (standardised over all 100 observations)
def relax(frame):
    z = lambda col, sign: sign * (frame[col] - df[col].mean()) / df[col].std(ddof=1)
    return (z("Δ HR", -1) + z("Δ Resp", -1) + z("Δ Emotion", +1)) / 3
ra, rb = relax(a), relax(b); dr = ra - rb
dm = a["Overall Memory Score"] - b["Overall Memory Score"]
comp = dict(relax_432=ra.mean(), relax_440=rb.mean(), relax_diff=dr.mean(), relax_dz=dr.mean() / dr.std(ddof=1),
            relax_t=stats.ttest_rel(ra, rb).statistic, relax_p=stats.ttest_rel(ra, rb).pvalue)

# ---- individual-level mediation check
med = {}
for v in ["Δ HR", "Δ Resp", "Δ Emotion"]:
    r, p = stats.pearsonr(a[v] - b[v], dm); med[v] = dict(r=r, p=p)
r, p = stats.pearsonr(dr, dm); med["relaxation composite"] = dict(r=r, p=p)
r432 = {v: stats.pearsonr(a[v], a["Overall Memory Score"]) for v in ["Δ HR", "Δ Resp", "Δ Emotion"]}
# order/age checks: age as moderator of the memory difference
age_r = stats.pearsonr(a["Age"], dm)
summary = dict(n=50, age_mean=a["Age"].mean(), age_sd=a["Age"].std(ddof=1), age_min=int(a["Age"].min()), age_max=int(a["Age"].max()),
               composite=comp, mediation_within_subject_diffs=med,
               corr_within_432={k: dict(r=v[0], p=v[1]) for k, v in r432.items()},
               age_vs_memory_gain=dict(r=age_r[0], p=age_r[1]))
json.dump(summary, open(f"{ROOT}/analysis/summary.json", "w"), indent=2, default=float)
print(res[["outcome", "mean_432", "mean_440", "mean_diff", "p_t", "cohen_dz", "pct_432_better"]].round(3).to_string())
print(json.dumps(summary, indent=1, default=float))

# ---- Figure 1: forest plot of standardised paired effects (Cohen's dz, 95% CI)
main = ["Overall Memory Score", "Word Recall", "Symbol Correct", "Hits", "False Alarms", "Δ HR", "Δ Resp", "Δ Emotion"]
labels = {"Overall Memory Score": "Overall memory score", "Word Recall": "Word recall", "Symbol Correct": "Symbol recognition correct",
          "Hits": "Recognition hits", "False Alarms": "False alarms (lower = better)", "Δ HR": "Δ Heart rate (lower = calmer)",
          "Δ Resp": "Δ Respiratory rate (lower = calmer)", "Δ Emotion": "Δ Emotional state (higher = better)"}
fig, ax = plt.subplots(figsize=(7.2, 4.2))
sub = res.set_index("outcome").loc[main]
for i, (name, r_) in enumerate(sub.iterrows()):
    n = 50; se_dz = np.sqrt(1 / n + r_.cohen_dz ** 2 / (2 * n))
    ax.errorbar(r_.cohen_dz, i, xerr=1.96 * se_dz, fmt="o", color=C432, ms=7, capsize=3, lw=1.5)
    ax.text(r_.cohen_dz, i + 0.33, f"d = {r_.cohen_dz:+.2f}", ha="center", va="bottom", fontsize=8.5, color=GRAY)
ax.axvline(0, color="#c3c2b7", lw=1); ax.set_yticks(range(len(main))); ax.set_yticklabels([labels[m] for m in main]); ax.invert_yaxis()
ax.set_xlabel("Paired effect size, Cohen's dz (432 Hz − 440 Hz) with 95% CI")
ax.set_title("Measured outcomes: 432 Hz versus 440 Hz (N = 50, within-subjects)")
fig.savefig(f"{ROOT}/figures/fig1_forest_measured.png"); plt.close(fig)

# ---- Figure 2: paired individual trajectories for the four primary outcomes
fig, axes = plt.subplots(1, 4, figsize=(11, 3.4))
for ax, v, ttl in zip(axes, ["Overall Memory Score", "Δ HR", "Δ Resp", "Δ Emotion"],
                      ["Memory score", "Δ Heart rate (bpm)", "Δ Resp. rate (/min)", "Δ Emotion (Likert)"]):
    rng = np.random.default_rng(0)
    for i in a.index:
        j = rng.uniform(-0.06, 0.06)
        ax.plot([0 + j, 1 + j], [a.loc[i, v], b.loc[i, v]], color="#c3c2b7", lw=0.8, alpha=0.8, zorder=1)
    ax.scatter(np.zeros(50) + rng.uniform(-0.06, 0.06, 50), a[v], color=C432, s=14, zorder=2, label="432 Hz")
    ax.scatter(np.ones(50) + rng.uniform(-0.06, 0.06, 50), b[v], color=C440, s=14, zorder=2, label="440 Hz")
    ax.plot([0, 1], [a[v].mean(), b[v].mean()], color="#0b0b0b", lw=2.2, marker="_", ms=18, zorder=3)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["432 Hz", "440 Hz"]); ax.set_title(ttl); ax.set_xlim(-0.4, 1.4)
axes[0].legend(loc="lower left", fontsize=8)
fig.suptitle("Every participant under both tunings (black = group mean)", y=1.02, fontsize=11, fontweight="semibold")
fig.savefig(f"{ROOT}/figures/fig2_paired_trajectories.png"); plt.close(fig)

# ---- Figure 3: within-person relaxation gain vs memory gain (mediation check)
fig, ax = plt.subplots(figsize=(5.2, 4))
ax.scatter(dr, dm, color=C432, s=26, alpha=0.85)
m, c = np.polyfit(dr, dm, 1); xs = np.linspace(dr.min(), dr.max(), 10)
ax.plot(xs, m * xs + c, color=C440, lw=2)
ax.set_xlabel("Relaxation gain, 432 − 440 (composite z-units)"); ax.set_ylabel("Memory gain, 432 − 440 (points)")
ax.set_title(f"Within-person coupling is absent (r = {med['relaxation composite']['r']:+.2f}, p = {med['relaxation composite']['p']:.2f})")
fig.savefig(f"{ROOT}/figures/fig3_mediation_scatter.png"); plt.close(fig)
print("figures written")
