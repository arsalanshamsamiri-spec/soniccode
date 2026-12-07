"""Repeat the synthetic-EEG experiment with different random seeds to see how variable the simulated EEG effect is."""
import os, sys, json, importlib.util
import numpy as np, pandas as pd
from scipy import stats
os.environ["RETUNIFY_IMPORT_ONLY"] = "1"
spec = importlib.util.spec_from_file_location("sim", os.path.join(os.path.dirname(__file__), "simulate_eeg.py")); m = importlib.util.module_from_spec(spec)
try: spec.loader.exec_module(m)
except SystemExit: pass
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
m.DUR = 90
rows = []
for seed in range(1, 13):
    sim = m.run(seed=seed)[0]
    for key in ["alpha_post", "theta_front", "beta_central", "alpha_beta"]:
        d = np.log(sim[f"{key}_432"]) - np.log(sim[f"{key}_440"])
        rows.append(dict(seed=seed, metric=key, pct_change=100 * (np.exp(d.mean()) - 1), cohen_dz=d.mean() / d.std(ddof=1), p=stats.ttest_rel(np.log(sim[f"{key}_432"]), np.log(sim[f"{key}_440"])).pvalue))
    for key in ["iaf", "coh"]:
        d = sim[f"{key}_432"] - sim[f"{key}_440"]
        rows.append(dict(seed=seed, metric=key, pct_change=np.nan, abs_change=d.mean(), cohen_dz=d.mean() / d.std(ddof=1), p=stats.ttest_rel(sim[f"{key}_432"], sim[f"{key}_440"]).pvalue))
    print("seed", seed, "done", flush=True)
rep = pd.DataFrame(rows); rep.to_csv(f"{ROOT}/simulation/replicate_results.csv", index=False)
agg = rep.groupby("metric").agg(dz_median=("cohen_dz", "median"), dz_min=("cohen_dz", "min"), dz_max=("cohen_dz", "max"),
                                pct_median=("pct_change", "median"), frac_p_lt_05=("p", lambda x: (x < 0.05).mean()))
agg.to_csv(f"{ROOT}/simulation/replicate_summary.csv"); print(agg.round(3).to_string())
