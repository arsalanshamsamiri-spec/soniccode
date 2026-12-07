"""
SONIC-EEG Day 13c: the fair comparison. A real CT shows bone very well but cannot tell
brain, CSF and blood in the venous sinuses apart (they all look like water to an
ultrasound model). So a CT-based plan uses the TRUE scalp + skull and treats everything
inside the skull as uniform brain (1530 m/s). This is what echo mapping must match.

Run:  python 14_ct_skull_baseline.py ernie_f0500kHz_z140_ang00 [...]
Out:  results/day13c_ct_skull.csv
"""
import csv, sys, importlib.util
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("echo", HERE / "12_skull_echo_mapping.py")
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
for name in sys.argv[1:]:
    g = np.load(m.SLICE_DIR / f"{name}_slice.npy")
    c, rho, a = m.medium_from_labels(g)
    inner = np.isin(g, m.BRAIN + [9, 6])
    cc, rc, ac = c.copy(), rho.copy(), a.copy()
    cc[inner], rc[inner], ac[inner] = m.ASSUMED["brain"]
    pW = m.cached("fire_water", lambda: None)
    oracle = m.cached(f"tr_oracle_{name}", lambda: m.tr_phases(c, rho, a))
    ph = m.tr_phases(cc, rc, ac)
    st = m.focus_stats(m.fire(c, rho, a, ph), pW, np.isin(g, m.BRAIN))
    row = dict(run=name, method="ct_skull_TR", pressure_at_target_pct_of_water=round(st["at_target_pct"], 1),
               focus_shift_mm=round(st["shift_mm"], 2), phase_error_vs_oracle_deg=round(m.phase_err_deg(ph, oracle), 1))
    print(row, flush=True)
    p = m.RES_DIR / "day13c_ct_skull.csv"; new = not p.exists()
    with open(p, "a", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(row)); 
        if new: wr.writeheader()
        wr.writerow(row)
