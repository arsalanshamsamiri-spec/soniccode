"""
Shared test bench for the overnight skull-echo push (Day 15).

Everything every experiment needs, so results are comparable:
  m                      the Day 13 module (skull_echo.py): grid, array, PROPS, tr_phases, fire, ...
  get_slice(z, ang)      a 256x256 ernie label slice (cut exactly like 07_ernie_skull_focus.py), cached
  TEST                   the HELD-OUT ernie slices (occipital).  Never train on these, never tune on them.
  train_ernie()          ernie slices far from the occiput (|angle| >= 70 deg) that MAY be used for training
  ping(g, kind)          echoes (64 elements x time, water reference removed) for a named ping
  evaluate(g, phases)    fire the 500 kHz beam with these phases into the TRUE slice -> % of water at target
  baseline_phases(...)   naive / oracle (full truth) / CT skull model phases
  extend(g)              pad a 160-row training skull to 256 rows (brain below)

Pings (all from the 48 mm array face, recorded on the 64 elements, grid cropped to 160 rows / 55 us):
  "pw1200"     Day 13/14 ping: 1.5-cycle 1.2 MHz plane wave, straight down
  "bb0"        broadband pulse (1.0 MHz centre, ~0.4-1.7 MHz), straight down
  "bbm12","bbp12"  the broadband pulse as a plane wave steered -12 / +12 deg
Run with OMP_NUM_THREADS=2 via ../run.sh.  A sim takes ~15-25 s.
"""
from pathlib import Path
import importlib.util, sys, os, json, hashlib
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(HERE))
spec = importlib.util.spec_from_file_location("skull_echo", HERE / "skull_echo.py")
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
from kwave.kgrid import kWaveGrid
from kwave.ksource import kSource
from kwave.ksensor import kSensor
from kwave_fast import kspaceFirstOrder

SLICES = HERE / "slices"; SLICES.mkdir(exist_ok=True)
PCACHE = HERE / "cache"; PCACHE.mkdir(exist_ok=True)
NX, NY, DX, DT, AR = m.NX, m.NY, m.DX, m.DT, m.ARRAY_ROW
NXC = 160                 # rows kept for echo simulations (48 mm)
TMAX = 55e-6
NT_E = int(np.ceil(TMAX / DT))
BONE, BRAIN = m.BONE, m.BRAIN

# ------------------------------------------------------------------ ernie slices
ORIG6 = [(125, 0), (125, 25), (140, 0), (140, 25), (155, 0), (155, 25)]
EXTRA = [(132, -20), (132, 10), (132, 40), (147, -20), (147, 10), (147, 40)]
TEST = ORIG6 + EXTRA      # held-out occipital slices (|angle| <= 40)
TRAIN_ERNIE_ALL = [(z, a) for z in (100, 112, 124, 136, 148, 160, 172) for a in range(70, 291, 15)]


def train_ernie():
    """usable ernie slices far from the occiput (|angle| >= 70 deg) -- allowed for training"""
    return [(z, a) for z, a in TRAIN_ERNIE_ALL if usable(get_slice(z, a))]


def slice_name(z, ang):
    return f"z{z:03d}_a{ang:+04.0f}"


_LAB = None


def get_slice(z, ang):
    p = SLICES / f"{slice_name(z, ang)}.npy"
    if p.exists():
        return np.load(p)
    if (z, ang) in ORIG6:         # identical to the Day 6 files
        g = np.load(m.SLICE_DIR / f"ernie_f0500kHz_z{z:03d}_ang{abs(ang):02.0f}_slice.npy")
    else:
        global _LAB
        s = importlib.util.spec_from_file_location("e07", ROOT / "07_ernie_skull_focus.py")
        e07 = importlib.util.module_from_spec(s); s.loader.exec_module(e07)
        if _LAB is None:
            _LAB = e07.load_ernie(ROOT / "m2m_ernie")
        g = e07.cut_slice(_LAB, z, float(ang))[0]
    g = np.asarray(g, np.uint8); np.save(p, g); return g


def usable(g):
    """bone under every element, and the inner skull surface shallower than 40 mm"""
    t = m.true_layers(g)
    return bool((t[:, 2] > 0.5).all() and ((t[:, 0] + t[:, 1] + t[:, 2]) < 40).all())


def extend(g):
    """pad a 160-row skull to the 256-row focusing grid with white matter (label 1) below"""
    if g.shape[0] == NX: return g
    out = np.ones((NX, NY), np.uint8); out[:g.shape[0]] = g; return out


# ------------------------------------------------------------------ media
def medium(g):
    c = np.zeros(g.shape); rho = np.zeros(g.shape); a = np.zeros(g.shape)
    for k, (ck, rk, ak) in m.PROPS.items():
        mm = g == k; c[mm], rho[mm], a[mm] = ck, rk, ak
    return c, rho, a


def ct_labels(g):
    """What a CT gives: scalp and bone exact; everything below the first bone that is not bone = uniform brain (2)."""
    g = g.copy()
    isb = np.isin(g, BONE)
    below = np.cumsum(isb, axis=0) > 0
    g[below & ~isb] = 2
    return g


# ------------------------------------------------------------------ pings
def _pulse(kind, t):
    if kind == "pw1200":
        f = 1.2e6; t0 = 1.5 / f; s = 0.6 / f
    else:
        f = 1.0e6; s = 0.35 / f; t0 = 3 * s
    return np.sin(2 * np.pi * f * (t - t0)) * np.exp(-((t - t0) / s) ** 2)


def _steer(kind):
    return {"bbm12": -12.0, "bbp12": 12.0}.get(kind, 0.0)


PINGS = ["pw1200", "bb0", "bbm12", "bbp12"]


def _run(c, rho, a, src_mask, src_p, sens_mask, Nt):
    kgrid = kWaveGrid(list(c.shape), [DX, DX]); kgrid.setTime(Nt, DT)
    s = kSource(); s.p_mask = src_mask; s.p = src_p
    sens = kSensor(mask=sens_mask, record=["p"])
    rec = np.asarray(kspaceFirstOrder(kgrid, m.kw_medium(c, rho, a), s, sens, pml_size=20, quiet=True, backend="fast")["p"])
    return rec


def ping_raw(c, rho, a, kind, pulse=None, steer_deg=None):
    """Raw recording (64 x NT_E). pulse(t) and steer_deg override the named ping."""
    t = np.arange(NT_E) * DT
    th = np.deg2rad(_steer(kind) if steer_deg is None else steer_deg)
    yc = m.Y_MM[m.PING_COLS] * 1e-3
    delay = (yc - yc.min()) * np.sin(th) / 1500.0 if th >= 0 else (yc - yc.max()) * np.sin(th) / 1500.0
    pf = (lambda tt: _pulse(kind, tt)) if pulse is None else pulse
    src = np.stack([pf(t - d) for d in delay])
    mask = np.zeros(c.shape, bool); mask[AR, m.PING_COLS] = True
    rec = _run(c, rho, a, mask, src, mask, NT_E)
    if rec.shape[0] != len(m.PING_COLS): rec = rec.T
    idx = m.ELEM_COLS - m.PING_COLS[0]
    return ((rec[idx - 1] + rec[idx] + rec[idx + 1]) / 3).astype(np.float32)


def water_ref(kind, pulse=None, steer_deg=None, tag=None):
    key = tag or kind
    p = PCACHE / f"water_{key}.npy"
    if p.exists(): return np.load(p)
    w = m.ASSUMED["water"]; sh = (NXC, NY)
    rec = ping_raw(np.full(sh, w[0]), np.full(sh, w[1]), np.full(sh, w[2]), kind, pulse, steer_deg)
    np.save(p, rec); return rec


def ping(g, kind="pw1200", pulse=None, steer_deg=None, tag=None):
    """Echoes of label grid g (any height; cropped to 160 rows), water reference subtracted. 64 x NT_E float32."""
    c, rho, a = medium(np.asarray(g[:NXC], np.uint8))
    return ping_raw(c, rho, a, kind, pulse, steer_deg) - water_ref(kind, pulse, steer_deg, tag)


# ------------------------------------------------------------------ focusing / evaluation
def tr_phases_labels(g):
    c, rho, a = medium(extend(g)); return m.tr_phases(c, rho, a)


def tr_phases_medium(c, rho, a):
    return m.tr_phases(c, rho, a)


def p_water():
    p = PCACHE / "fire_water.npy"
    if p.exists(): return np.load(p)
    w = m.ASSUMED["water"]
    x = m.fire(np.full((NX, NY), w[0]), np.full((NX, NY), w[1]), np.full((NX, NY), w[2]), m.naive_phases())
    np.save(p, x); return x


def evaluate(g, phases, return_field=False):
    """Fire 500 kHz with these 64 phases into TRUE slice g. Returns dict(at_target_pct, peak_pct, shift_mm)."""
    c, rho, a = medium(g)
    p = m.fire(c, rho, a, np.asarray(phases, float))
    st = {k: float(v) for k, v in m.focus_stats(p, p_water(), np.isin(g, BRAIN)).items()}
    return (st, p) if return_field else st


def baseline_phases(z, ang):
    """naive, oracle (TR through the full truth) and CT-skull-model phases, cached."""
    p = PCACHE / f"base_{slice_name(z, ang)}.npz"
    if p.exists(): return dict(np.load(p))
    g = get_slice(z, ang)
    d = dict(naive=m.naive_phases(), oracle=tr_phases_labels(g), ct=tr_phases_labels(ct_labels(g)))
    np.savez(p, **d); return d


def layered_phases(est64):
    """Day 13 layered model (water|soft|bone|brain) from per-element (d0, d1, d2_equiv) in mm -> TR phases."""
    full = np.stack([np.interp(np.arange(NY), m.ELEM_COLS, est64[:, k]) for k in range(3)], 1)
    ce, re, ae, _ = m.layered_medium(full[:, 0], full[:, 1], full[:, 2])
    return m.tr_phases(ce, re, ae)


def phase_err_deg(ph, ref):
    return m.phase_err_deg(ph, ref)


def score_file(path):
    """Read a results CSV (columns: slice, method, at_target_pct) and print the mean per method."""
    import pandas as pd
    d = pd.read_csv(path); print(d.groupby("method").at_target_pct.agg(["mean", "min", "count"]))


# ------------------------------------------------------------------ shared protocol for all experiments
DATA = HERE / "data"
RESULTS = HERE / "results"; RESULTS.mkdir(exist_ok=True)


def val_ernie():
    """ernie slices away from the occiput reserved for VALIDATION / model selection (never train on them)."""
    return train_ernie()[::3]


def data_ids(kind="all"):
    """ids of finished training files. kind: 'proc' (random skulls), 'ernie_fit' (ernie, trainable), 'ernie_val', 'all' (= proc + ernie_fit)"""
    ids = sorted(p.stem for p in DATA.glob("*.npz") if ".tmp" not in p.name)
    pe = [i for i in ids if i[0] == "e"]
    ev = {f"e{z}_{a}" for z, a in val_ernie()}
    if kind == "proc": return [i for i in ids if i[0] == "p"]
    if kind == "ernie_val": return [i for i in pe if i in ev]
    if kind == "ernie_fit": return [i for i in pe if i not in ev]
    return [i for i in ids if i[0] == "p"] + [i for i in pe if i not in ev]


def load(i):
    return dict(np.load(DATA / f"{i}.npz"))


def test_echoes(z, ang, kind):
    """echoes of a held-out TEST slice for a named ping (cached)."""
    p = PCACHE / f"test_{slice_name(z, ang)}_{kind}.npy"
    if p.exists(): return np.load(p)
    e = ping(get_slice(z, ang), kind); np.save(p, e); return e


def write_rows(name, rows):
    """append result rows (dicts with at least slice, method, at_target_pct) to results/<name>.csv"""
    import csv
    f = RESULTS / f"{name}.csv"; new = not f.exists()
    keys = list(rows[0])
    with open(f, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore")
        if new: w.writeheader()
        w.writerows(rows)
