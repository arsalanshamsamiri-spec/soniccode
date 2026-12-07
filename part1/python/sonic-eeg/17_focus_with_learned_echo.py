"""
SONIC-EEG Day 14 (part 3): focus through ernie's skull using the skull map read by the
trained model (16_train_echo_model.py), exactly the Day 13 pipeline otherwise:
layered skull (water | scalp | bone | brain) under every element -> time-reversal phases
through that model -> fire into the REAL slice -> pressure at the 45 mm target.

Also runs the same layered model built from the TRUE layers (zero measurement error),
which is the best this layered approach can ever do.

Run:  python 17_focus_with_learned_echo.py <run> [<run> ...] [--est ernie_estimates.npz] [--methods trees,truth]
Out:  results/day14_focusing.csv
"""
import sys, csv, importlib.util
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("echo", HERE / "12_skull_echo_mapping.py")
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
args = [a for a in sys.argv[1:] if not a.startswith("--")]
estf = sys.argv[sys.argv.index("--est") + 1] if "--est" in sys.argv else "ernie_estimates.npz"
est = np.load(HERE / "learned_echo" / estf)
w = m.ASSUMED["water"]
for name in args:
    g = np.load(m.SLICE_DIR / f"{name}_slice.npy"); c, rho, a = m.medium_from_labels(g)
    inside = np.isin(g, m.BRAIN)
    pW = m.cached("fire_water", lambda: m.fire(np.full((m.NX, m.NY), w[0]), np.full((m.NX, m.NY), w[1]),
                                                np.full((m.NX, m.NY), w[2]), m.naive_phases()))
    for meth in (sys.argv[sys.argv.index("--methods") + 1].split(",") if "--methods" in sys.argv else ["trees", "truth"]):
        e = est[f"{name}__{meth}"]
        full = np.stack([np.interp(np.arange(m.NY), m.ELEM_COLS, e[:, k]) for k in range(3)], 1)
        ce, re, ae, _ = m.layered_medium(full[:, 0], full[:, 1], full[:, 2])
        ph = m.tr_phases(ce, re, ae); p = m.fire(c, rho, a, ph)
        st = m.focus_stats(p, pW, inside)
        np.save(m.CACHE / f"day14_field_{name}_{meth}_{estf.replace('.npz','')}.npy", p.astype(np.float32))
        row = dict(run=name, estimate_file=estf, method=f"learned_echo_{meth}_TR" if meth != "truth" else "layered_true_skull_TR",
                   pressure_at_target_pct_of_water=round(st["at_target_pct"], 1),
                   peak_in_brain_pct_of_water=round(st["peak_pct"], 1), focus_shift_mm=round(st["shift_mm"], 2))
        print(row, flush=True)
        pth = HERE / "results" / "day14_focusing.csv"; new = not pth.exists()
        with open(pth, "a", newline="") as fh:
            wr = csv.DictWriter(fh, fieldnames=list(row))
            if new: wr.writeheader()
            wr.writerow(row)
