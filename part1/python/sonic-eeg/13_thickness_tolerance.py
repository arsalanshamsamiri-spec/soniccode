"""
SONIC-EEG Day 13b: how accurately must the helmet measure the skull?

Takes the TRUE skull under each element (outer surface + travel-time-equivalent bone
thickness, from the Day 6 slices), adds a known measurement error, builds the simple
layered skull from it (same as 12_skull_echo_mapping.py), focuses with time reversal
through that model, and fires into the real slice. Error = 0 shows the best a
"layered skull" model can ever do; larger errors show how fast focusing falls apart.

Run:  python 13_thickness_tolerance.py ernie_f0500kHz_z140_ang00 0,0.25,0.5,1,2
Out:  results/day13b_tolerance.csv
"""
import csv, sys, importlib.util
from pathlib import Path
import numpy as np
from scipy import ndimage
HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("echo", HERE / "12_skull_echo_mapping.py")
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)

name = sys.argv[1]
sigmas = [float(s) for s in sys.argv[2].split(",")]
g = np.load(m.SLICE_DIR / f"{name}_slice.npy")
c, rho, a = m.medium_from_labels(g)
truth = m.true_layers(g)
inside = np.isin(g, m.BRAIN)
w = m.ASSUMED["water"]
pW = m.cached("fire_water", lambda: None)
oracle = m.cached(f"tr_oracle_{name}", lambda: m.tr_phases(c, rho, a))
rng = np.random.default_rng(1)
noise = ndimage.uniform_filter1d(rng.standard_normal(m.N_ELEMENTS), 3, mode="nearest")
noise /= noise.std()
rows = []
for s in sigmas:
    est = truth[:, [0, 1, 3]].copy(); est[:, 2] = np.clip(est[:, 2] + s * noise, 1.0, None)
    full = np.stack([np.interp(np.arange(m.NY), m.ELEM_COLS, est[:, k]) for k in range(3)], 1)
    ce, re, ae, _ = m.layered_medium(full[:, 0], full[:, 1], full[:, 2])
    ph = m.tr_phases(ce, re, ae)
    st = m.focus_stats(m.fire(c, rho, a, ph), pW, inside)
    rows.append(dict(run=name, thickness_error_sd_mm=s, pressure_at_target_pct_of_water=round(st["at_target_pct"], 1),
                     focus_shift_mm=round(st["shift_mm"], 2), phase_error_vs_oracle_deg=round(m.phase_err_deg(ph, oracle), 1)))
    print(rows[-1], flush=True)
p = m.RES_DIR / "day13b_tolerance.csv"; new = not p.exists()
with open(p, "a", newline="") as fh:
    wr = csv.DictWriter(fh, fieldnames=list(rows[0])); 
    if new: wr.writeheader()
    wr.writerows(rows)
