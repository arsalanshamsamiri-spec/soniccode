"""Baselines on the held-out ernie slices: naive, CT skull model, full truth (oracle), layered model with perfect thickness.
Run: ../run.sh baselines.py [i0 i1]   -> results/baselines.csv (one row per slice x method)"""
import sys, csv
from common import *
RES = HERE / "results"; RES.mkdir(exist_ok=True)
sl = TEST[int(sys.argv[1]):int(sys.argv[2])] if len(sys.argv) > 2 else TEST
for z, a in sl:
    g = get_slice(z, a); ph = baseline_phases(z, a)
    t = m.true_layers(g)
    ph["layered_true"] = layered_phases(t[:, [0, 1, 3]])
    rows = []
    for k, p in ph.items():
        st = evaluate(g, p)
        rows.append(dict(slice=slice_name(z, a), method=k, at_target_pct=round(st["at_target_pct"], 2),
                         peak_pct=round(st["peak_pct"], 2), shift_mm=round(st["shift_mm"], 2),
                         bone_mm_mean=round(t[:, 2].mean(), 2), bone_mm_max=round(t[:, 2].max(), 2), usable=usable(g)))
        print(rows[-1], flush=True)
    f = RES / "baselines.csv"; new = not f.exists()
    with open(f, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]));
        if new: w.writeheader()
        w.writerows(rows)
