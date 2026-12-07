"""
SONIC-EEG Day 13: let the helmet map the skull itself (no CT scan).

Until now every time-reversal (TR) focus used a perfect copy of ernie's skull,
which in real life would come from a CT scan. Here the array first works as a
SONAR: it sends a short ping, listens to the echoes from the scalp, the outer
skull surface and the inner skull surface, and fits a simple layered model
(water | soft tissue | bone | brain) under every element. That estimated skull
is then used to compute the focusing delays, and the beam is fired into the
REAL ernie slice. We compare:

    water        no skull (reference, 100 %)
    naive        straight-line delays, skull ignored
    oracle_TR    TR through the true slice (what a CT would give)          [upper bound]
    echo500_TR   TR through the skull estimated from 500 kHz echoes (the helmet's own elements)
    echo1200_TR  TR through the skull estimated from 1.2 MHz echoes (small extra probe)
    echo1200_ray simple ray delays through the 1.2 MHz estimate (no simulation at run time)

Inputs : ernie_focus/<run>_slice.npy   (saved by 07_ernie_skull_focus.py, Day 6)
Outputs: echo_map/<run>.png, echo_map/<run>_estimate.npz, results/day13_echo_mapping.csv

Run:  python 12_skull_echo_mapping.py                 (all six Day 6 slices)
      python 12_skull_echo_mapping.py ernie_f0500kHz_z140_ang00
      python 12_skull_echo_mapping.py ernie_f0500kHz_z140_ang00 --cbone 2520   (wrong bone speed test)
"""
from pathlib import Path
import csv, sys, time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import ndimage
from scipy.signal import hilbert

from kwave.kgrid import kWaveGrid
from kwave.kmedium import kWaveMedium
from kwave.ksource import kSource
from kwave.ksensor import kSensor
import sys as _s; _s.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent)); from kwave_fast import kspaceFirstOrder

BACKEND = "fast"
DX = 0.3e-3
NX, NY = 256, 256
N_ELEMENTS = 64
PITCH_MM = 0.75
ARRAY_ROW = 10
TARGET_DEPTH_MM = 45.0
F0 = 500e3                    # the focusing (tagging) frequency, same as Day 6
ECHO_FREQS = [500e3, 1.2e6]   # ping frequencies
ECHO_TMAX = 80e-6
THICKNESS_MIN_FREQ = 1e6      # below this the echoes cannot resolve the inner skull surface
AVERAGE_BONE_MM = 7.0         # population-average occipital thickness used when thickness is unknown             # listen for 80 us after the ping (about 6 cm of round trip)

PROPS = {  # same as 07_ernie_skull_focus.py
    0: (1500, 1000, 0.0022), 1: (1546, 1046, 0.6), 2: (1546, 1046, 0.6), 3: (1504, 1007, 0.0022),
    4: (2800, 1850, 8.0), 5: (1610, 1090, 0.8), 6: (1532, 1010, 0.1), 7: (2800, 1850, 8.0),
    8: (2300, 1700, 8.0), 9: (1578, 1050, 0.2), 10: (1588, 1090, 0.8),
}
BONE = [4, 7, 8]
BRAIN = [1, 2, 3]
SOFT = [5, 6, 9, 10]

# What the helmet ASSUMES when it turns echoes into a skull (it never sees the true labels).
ASSUMED = dict(water=(1500, 1000, 0.0022), soft=(1610, 1090, 0.8), bone=(2800, 1850, 8.0), brain=(1530, 1030, 0.4))

HERE = Path(__file__).resolve().parent
SLICE_DIR = HERE / "ernie_focus"
OUT_DIR = HERE / "echo_map"; OUT_DIR.mkdir(exist_ok=True)
RES_DIR = HERE / "results"; RES_DIR.mkdir(exist_ok=True)
CACHE = OUT_DIR / "cache"; CACHE.mkdir(exist_ok=True)

ELEM_COLS = (NY // 2 + (np.arange(N_ELEMENTS) - (N_ELEMENTS - 1) / 2) * PITCH_MM / (DX * 1e3)).round().astype(int)
ARRAY_MASK = np.zeros((NX, NY), dtype=bool); ARRAY_MASK[ARRAY_ROW, ELEM_COLS] = True
X_MM = np.arange(NX) * DX * 1e3
Y_MM = (np.arange(NY) - NY // 2) * DX * 1e3
TARGET = (ARRAY_ROW + int(round(TARGET_DEPTH_MM / (DX * 1e3))), NY // 2)


# ---------------------------------------------------------------- media
def medium_from_labels(g):
    c = np.zeros((NX, NY)); rho = np.zeros((NX, NY)); a = np.zeros((NX, NY))
    for k, (ck, rk, ak) in PROPS.items():
        m = g == k; c[m], rho[m], a[m] = ck, rk, ak
    return c, rho, a


def layered_medium(d0, d1, d2, cbone=None):
    """Build a full grid from per-column layer thicknesses (mm): water d0, soft d1, bone d2, then brain."""
    bone = dict(ASSUMED);
    if cbone: bone["bone"] = (cbone,) + ASSUMED["bone"][1:]
    c = np.zeros((NX, NY)); rho = np.zeros((NX, NY)); a = np.zeros((NX, NY)); lab = np.zeros((NX, NY), int)
    depth = (np.arange(NX) - ARRAY_ROW)[:, None] * DX * 1e3     # mm below the array
    b0, b1, b2 = d0[None, :], (d0 + d1)[None, :], (d0 + d1 + d2)[None, :]
    zones = [(depth < b0, "water", 0), ((depth >= b0) & (depth < b1), "soft", 5),
             ((depth >= b1) & (depth < b2), "bone", 7), (depth >= b2, "brain", 2)]
    for m, name, l in zones:
        ck, rk, ak = bone[name]
        c[m], rho[m], a[m], lab[m] = ck, rk, ak, l
    return c, rho, a, lab


def kw_medium(c, rho, a):
    return kWaveMedium(sound_speed=c, density=rho, alpha_coeff=a, alpha_power=1.5)


def run(c, rho, a, src_mask, src_p, sens_mask, Nt, dt, record="p"):
    kgrid = kWaveGrid([NX, NY], [DX, DX]); kgrid.setTime(Nt, dt)
    s = kSource(); s.p_mask = src_mask; s.p = src_p
    sens = kSensor(mask=sens_mask, record=[record])
    out = np.asarray(kspaceFirstOrder(kgrid, kw_medium(c, rho, a), s, sens, pml_size=20, quiet=True, backend=BACKEND)[record])
    return out


# ---------------------------------------------------------------- step 1: the ping
DT = 0.3 * DX / 2800.0


def ping_signal(f):
    Nt = int(np.ceil(ECHO_TMAX / DT)); t = np.arange(Nt) * DT
    t0 = 1.5 / f; sig = 0.6 / f
    return Nt, t, np.sin(2 * np.pi * f * (t - t0)) * np.exp(-((t - t0) / sig) ** 2)


# For the ping the whole aperture face is driven as one continuous strip (a plane wave), so the
# 0.75 mm point-element spacing does not create grating lobes at 1.2 MHz. Each element then
# "listens" with the 3 grid points under it.
PING_COLS = np.arange(ELEM_COLS[0] - 1, ELEM_COLS[-1] + 2)
PING_MASK = np.zeros((NX, NY), dtype=bool); PING_MASK[ARRAY_ROW, PING_COLS] = True


def echo_record(c, rho, a, f):
    Nt, t, p = ping_signal(f)
    rec = run(c, rho, a, PING_MASK, np.repeat(p[None, :], len(PING_COLS), 0), PING_MASK, Nt, DT)
    if rec.shape[0] != len(PING_COLS): rec = rec.T
    idx = ELEM_COLS - PING_COLS[0]
    return (rec[idx - 1] + rec[idx] + rec[idx + 1]) / 3


def cached(name, fn):
    p = CACHE / f"{name}.npy"
    if p.exists(): return np.load(p)
    x = fn(); np.save(p, x); return x


CAL_DEPTH_MM = 6.0


def references(f):
    """Water-only recording (to cancel the outgoing ping) and a flat water->bone block (to learn the pulse shape)."""
    w = ASSUMED["water"]
    water = cached(f"water_{f/1e3:.0f}k", lambda: echo_record(np.full((NX, NY), w[0]), np.full((NX, NY), w[1]),
                                                                np.full((NX, NY), w[2]), f))
    z = np.zeros(NY)
    c, rho, a, _ = layered_medium(z + CAL_DEPTH_MM, z, z + 60.0)    # bone half-space 6 mm below the array
    cal = cached(f"cal_{f/1e3:.0f}k", lambda: echo_record(c, rho, a, f))
    return water, cal - water


# ---------------------------------------------------------------- step 2: fit a layered skull under every element
def kvec(fr, props, cbone=None):
    c, rho, adb = props
    alpha = adb * (fr / 1e6) ** 1.5 * 100 / 8.686          # Np/m
    return 2 * np.pi * fr / c - 1j * alpha, rho * c


def stack_reflection(fr, d1, d2, cbone=None):
    """Normal-incidence reflection of soft(d1)|bone(d2)|brain seen from water. d in metres, broadcastable."""
    bprops = ASSUMED["bone"] if cbone is None else (cbone,) + ASSUMED["bone"][1:]
    _, Zw = kvec(fr, ASSUMED["water"]); k1, Z1 = kvec(fr, ASSUMED["soft"]); k2, Z2 = kvec(fr, bprops)
    _, Z3 = kvec(fr, ASSUMED["brain"])
    r01, r12, r23 = (Z1 - Zw) / (Z1 + Zw), (Z2 - Z1) / (Z2 + Z1), (Z3 - Z2) / (Z3 + Z2)
    e2 = np.exp(-2j * k2 * d2); R1 = (r12 + r23 * e2) / (1 + r12 * r23 * e2)
    e1 = np.exp(-2j * k1 * d1); return (r01 + R1 * e1) / (1 + r01 * R1 * e1)


def fit_element(y, cal, f, cbone=None):
    """Two steps. (1) Outer surface: fit water gap d0 and soft tissue d1 with the bone treated as
    infinitely thick (the strong first echoes). (2) Inner surface: subtract that model and slide a
    matched filter for the inner-table echo (negative reflection, delayed and attenuated by the bone)
    along the remaining trace; keep the strongest match."""
    n = len(y); fr = np.fft.rfftfreq(n, DT)
    Y, C = np.fft.rfft(y), np.fft.rfft(cal)
    kw, Zw = kvec(fr, ASSUMED["water"]); _, Zb = kvec(fr, ASSUMED["bone"])
    rwb = (Zb - Zw) / (Zb + Zw)
    P = C / (rwb * np.exp(-2j * kw * CAL_DEPTH_MM * 1e-3))        # the ping as it leaves the element
    band = np.abs(P) > 0.15 * np.abs(P).max()
    fr, Y, P, kw = fr[band], Y[band], P[band], kw[band]
    k1, _ = kvec(fr, ASSUMED["soft"])
    k2, _ = kvec(fr, ASSUMED["bone"] if cbone is None else (cbone,) + ASSUMED["bone"][1:])

    # step 1: outer surface
    D0, D1 = [g.ravel() for g in np.meshgrid(np.arange(0, 26, 0.15), np.arange(0, 16.1, 0.15), indexing="ij")]
    best = None; bs = -1
    for i in range(0, len(D0), 4000):
        d0, d1 = D0[i:i + 4000], D1[i:i + 4000]
        M = P[None, :] * np.exp(-2j * kw[None, :] * d0[:, None] * 1e-3) * \
            stack_reflection(fr[None, :], d1[:, None] * 1e-3, 1.0, cbone)    # 1 m of bone = no inner echo
        num = np.real((np.conj(M) * Y[None, :]).sum(1))
        sc = np.where(num > 0, num ** 2 / (np.abs(M) ** 2).sum(1), 0); j = np.argmax(sc)
        if sc[j] > bs: bs, best, Mb, ab = sc[j], (d0[j], d1[j]), M[j], num[j] / (np.abs(M[j]) ** 2).sum()
    d0, d1 = best
    # remove the fitted outer echoes, then time-gate away what is left of them: anything within
    # 1.5 ping lengths of the outer bone echo cannot be told apart from it (resolution limit).
    Rf = np.zeros(len(band), complex); Rf[band] = Y - ab * Mb
    r = np.fft.irfft(Rf, n)
    t_outer = 2 * (d0 * 1e-3 / ASSUMED["water"][0] + d1 * 1e-3 / ASSUMED["soft"][0]) + 1.5 / f
    r[np.arange(n) * DT < t_outer + 1.5 * 2.0 / f] = 0
    R = np.fft.rfft(r)[band]
    # step 2: inner surface
    D2 = D2_GRID
    T = -P[None, :] * np.exp(-2j * (kw * d0 + k1 * d1)[None, :] * 1e-3) * np.exp(-2j * k2[None, :] * D2[:, None] * 1e-3)
    num = np.real((np.conj(T) * R[None, :]).sum(1))
    curve = np.where(num > 0, num ** 2 / (np.abs(T) ** 2).sum(1), 0)
    return d0, d1, curve / (curve.max() + 1e-30)


D2_GRID = np.arange(1.5, 16.0, 0.05)
MIN_BONE_MM = 3.0
SMOOTH = 0.6   # penalty per mm of thickness jump between neighbouring elements (0.75 mm apart)


LAST_ECHO_LEVEL = 0.3


def track_inner_surface(curves):
    """Inner table = the DEEPEST strong echo. Echoes from the diploe (the spongy middle layer) come
    earlier; beyond the inner table there is only brain/CSF, whose echoes are ~30x weaker. So for each
    element take the largest thickness whose matched-filter score is above LAST_ECHO_LEVEL of that
    element's best score (refined to the local peak), then smooth across neighbouring elements."""
    ok = D2_GRID >= MIN_BONE_MM
    picks = []
    for c in curves:
        c = np.where(ok, c, 0); c = c / (c.max() + 1e-30)
        idx = np.nonzero(c > LAST_ECHO_LEVEL)[0]
        j = idx.max() if len(idx) else np.argmax(c)
        while j + 1 < len(c) and c[j + 1] >= c[j]: j += 1       # climb to the local peak
        while j - 1 >= 0 and c[j - 1] > c[j]: j -= 1
        picks.append(D2_GRID[j])
    return ndimage.median_filter(np.array(picks), size=5, mode="nearest")


def estimate_skull(rec, water, cal, f, cbone=None):
    y = rec - water
    fits = [fit_element(y[i], cal[i], f, cbone) for i in range(N_ELEMENTS)]
    est = np.array([(a, b, 0.0) for a, b, _ in fits])
    est[:, :2] = ndimage.median_filter(est[:, :2], size=(3, 1), mode="nearest")      # drop single-element glitches
    est[:, 2] = track_inner_surface(np.array([c for _, _, c in fits]))
    if f < THICKNESS_MIN_FREQ:
        # At 500 kHz the ping is ~4 us long, longer than the round trip through the bone, so the inner
        # echo is buried in the outer one (test it: the raw picks are kept in raw_d2). The helmet then
        # only knows WHERE the skull starts, and assumes an average occipital thickness.
        est = np.column_stack([est, est[:, 2]]); est[:, 2] = AVERAGE_BONE_MM
        return est, np.stack([np.interp(np.arange(NY), ELEM_COLS, est[:, k]) for k in range(3)], 1)
    est = np.column_stack([est, est[:, 2]])
    cols = np.arange(NY)
    full = np.stack([np.interp(cols, ELEM_COLS, est[:, k]) for k in range(3)], 1)    # extend to every column
    return est, full


def true_layers(g):
    """Truth under each element: water gap, soft tissue to first bone, first contiguous bone run (mm)."""
    out = []
    for c in ELEM_COLS:
        col = g[ARRAY_ROW:, c]
        first = np.argmax(col > 0); fb = np.argmax(np.isin(col, BONE))
        run_ = np.isin(col[fb:], BONE); end = np.argmax(~run_) if (~run_).any() else len(run_)
        cb = np.array([PROPS[k][0] for k in col[fb:fb + end]])
        equiv = ASSUMED["bone"][0] * (DX * 1e3 / cb).sum()      # thickness that gives the same travel time at 2800 m/s
        out.append((first * DX * 1e3, (fb - first) * DX * 1e3, end * DX * 1e3, equiv))
    return np.array(out)


# ---------------------------------------------------------------- step 3: focus with the estimate, fire into the truth
NT_F = int(np.ceil(2.0 * (NX * DX) / 1500.0 / DT))
T_F = np.arange(NT_F) * DT
RAMP = np.clip(T_F / (3 / F0), 0, 1)


def tr_phases(c, rho, a):
    m = np.zeros((NX, NY), bool); m[TARGET] = True
    rec = run(c, rho, a, m, (RAMP * np.sin(2 * np.pi * F0 * T_F))[None, :], ARRAY_MASK, NT_F, DT)
    if rec.shape[0] != N_ELEMENTS: rec = rec.T
    win = T_F > T_F[-1] - 20 / F0
    return -np.angle((rec[:, win] * np.exp(-1j * 2 * np.pi * F0 * T_F[win])[None, :]).sum(1))


def fire(c, rho, a, phases):
    src = RAMP[None, :] * np.sin(2 * np.pi * F0 * T_F[None, :] + phases[:, None])
    return run(c, rho, a, ARRAY_MASK, src, np.ones((NX, NY), bool), NT_F, DT, record="p_max").reshape((NX, NY))


def naive_phases():
    d = np.hypot(X_MM[TARGET[0]] - X_MM[ARRAY_ROW], Y_MM[TARGET[1]] - Y_MM[ELEM_COLS]) * 1e-3
    return 2 * np.pi * F0 * (d - d.max()) / 1500.0


def ray_phases(c):
    """Straight rays element->target through the ESTIMATED sound-speed map (no refraction, no simulation)."""
    ph = naive_phases().copy()
    for i, col in enumerate(ELEM_COLS):
        n = 400; r = np.linspace(ARRAY_ROW, TARGET[0], n); q = np.linspace(col, TARGET[1], n)
        L = np.hypot(TARGET[0] - ARRAY_ROW, TARGET[1] - col) * DX
        cs = ndimage.map_coordinates(c, [r, q], order=1)
        dtt = np.trapezoid(1 / cs - 1 / 1500.0, dx=L / (n - 1))   # extra (negative) travel time
        ph[i] += 2 * np.pi * F0 * dtt
    return ph


def focus_stats(p, pW, inside):
    tr, tc = TARGET
    pb = np.where(inside, p, 0); i, j = np.unravel_index(np.argmax(pb), pb.shape)
    shift = np.hypot(X_MM[i] - X_MM[tr], Y_MM[j] - Y_MM[tc])
    return dict(at_target_pct=100 * p[tr, tc] / pW[tr, tc], peak_pct=100 * pb[i, j] / pW[tr, tc], shift_mm=shift)


def phase_err_deg(ph, ref):
    d = np.angle(np.exp(1j * (ph - ref))); d -= np.angle(np.exp(1j * d).mean())   # ignore a common offset
    return np.degrees(np.sqrt((d ** 2).mean()))


# ---------------------------------------------------------------- main
def process(name, cbone=None):
    t0 = time.time(); tag = name + (f"_cbone{cbone:.0f}" if cbone else "")
    g = np.load(SLICE_DIR / f"{name}_slice.npy")
    c, rho, a = medium_from_labels(g)
    truth = true_layers(g)
    inside = np.isin(g, BRAIN)

    est = {}
    for f in ECHO_FREQS:
        water, cal = references(f)
        rec = cached(f"echo_{name}_{f/1e3:.0f}k", lambda: echo_record(c, rho, a, f))
        e, full = estimate_skull(rec, water, cal, f, cbone)
        est[f] = (e, full, rec - water)
        print(f"  {tag} {f/1e3:.0f} kHz fit done ({time.time()-t0:.0f} s)", flush=True)

    w = ASSUMED["water"]
    pW = cached("fire_water", lambda: fire(np.full((NX, NY), w[0]), np.full((NX, NY), w[1]), np.full((NX, NY), w[2]), naive_phases()))
    ph = {"naive": naive_phases(), "oracle_TR": cached(f"tr_oracle_{name}", lambda: tr_phases(c, rho, a))}
    maps = {}
    for f in ECHO_FREQS:
        full = est[f][1]
        ce, re, ae, lab = layered_medium(full[:, 0], full[:, 1], full[:, 2], cbone)
        maps[f] = lab
        ph[f"echo{f/1e3:.0f}_TR"] = tr_phases(ce, re, ae)
        if f == ECHO_FREQS[-1]:
            ph[f"echo{f/1e3:.0f}_ray"] = ray_phases(ce)

    rows, fields = [], {}
    for meth, phase in ph.items():
        p = fire(c, rho, a, phase); fields[meth] = p
        st = focus_stats(p, pW, inside)
        rows.append(dict(run=name, bone_speed_assumed=cbone or ASSUMED["bone"][0], method=meth,
                         pressure_at_target_pct_of_water=round(st["at_target_pct"], 1),
                         peak_in_brain_pct_of_water=round(st["peak_pct"], 1), focus_shift_mm=round(st["shift_mm"], 2),
                         phase_error_vs_oracle_deg=round(phase_err_deg(phase, ph["oracle_TR"]), 1)))
    for f in ECHO_FREQS:
        e = est[f][0]
        err_out = (e[:, 0] + e[:, 1]) - (truth[:, 0] + truth[:, 1])      # outer bone surface depth
        err_th = e[:, 2] - truth[:, 3]          # vs travel-time-equivalent thickness (what focusing needs)
        err_raw = e[:, 3] - truth[:, 3]
        for r in rows:
            if r["method"].startswith(f"echo{f/1e3:.0f}"):
                r.update(outer_surface_err_mm_rms=round(np.sqrt((err_out ** 2).mean()), 2),
                         thickness_err_mm_mean=round(err_th.mean(), 2), thickness_err_mm_rms=round(np.sqrt((err_th ** 2).mean()), 2),
                         raw_echo_thickness_err_mm_rms=round(np.sqrt((err_raw ** 2).mean()), 2))
    for r in rows:
        r.update(true_bone_mm_mean=round(truth[:, 2].mean(), 2))

    csv_path = RES_DIR / "day13_echo_mapping.csv"
    keys = ["run", "bone_speed_assumed", "method", "pressure_at_target_pct_of_water", "peak_in_brain_pct_of_water",
            "focus_shift_mm", "phase_error_vs_oracle_deg", "true_bone_mm_mean", "outer_surface_err_mm_rms",
            "thickness_err_mm_mean", "thickness_err_mm_rms", "raw_echo_thickness_err_mm_rms"]
    new = not csv_path.exists()
    with open(csv_path, "a", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=keys, restval="")
        if new: wr.writeheader()
        wr.writerows(rows)
    np.savez_compressed(OUT_DIR / f"{tag}_estimate.npz", truth=truth,
                        **{f"est_{f/1e3:.0f}k": est[f][0] for f in ECHO_FREQS},
                        **{f"phase_{k}": v for k, v in ph.items()})
    picture(tag, g, truth, est, maps, fields, pW, rows)
    for r in rows:
        print(f"  {tag:40s} {r['method']:13s} {r['pressure_at_target_pct_of_water']:6.1f}%  miss {r['focus_shift_mm']:5.1f} mm  "
              f"phase err {r['phase_error_vs_oracle_deg']:5.1f} deg", flush=True)
    print(f"{tag} done in {time.time()-t0:.0f} s", flush=True)


def picture(tag, g, truth, est, maps, fields, pW, rows):
    from importlib import import_module
    COLORS = {0: (0.05, 0.05, 0.2), 5: (1.0, 0.65, 0.52), 10: (0.85, 0.45, 0.4), 9: (0.7, 0.1, 0.15),
              7: (1.0, 0.93, 0.70), 4: (1.0, 0.93, 0.70), 8: (0.85, 0.75, 0.45), 3: (0.41, 0.64, 1.0),
              2: (0.55, 0.55, 0.55), 1: (0.85, 0.85, 0.85), 6: (0.3, 0.8, 0.3)}
    ext = [Y_MM[0], Y_MM[-1], X_MM[-1], X_MM[0]]
    rgb = lambda lab: np.stack([sum((lab == k) * col[i] for k, col in COLORS.items()) for i in range(3)], -1)
    fig, ax = plt.subplots(2, 4, figsize=(19, 9.5))
    ax[0, 0].imshow(rgb(g), extent=ext); ax[0, 0].set_title("True slice (what a CT would show)")
    f1, f2 = ECHO_FREQS
    ax[0, 1].imshow(rgb(maps[f2]), extent=ext); ax[0, 1].set_title(f"Skull from {f2/1e6:.1f} MHz echoes")
    ax[0, 2].imshow(rgb(maps[f1]), extent=ext); ax[0, 2].set_title(f"{f1/1e3:.0f} kHz echoes: outer surface + average thickness")
    for a_ in ax[0, :3]:
        a_.set_ylim(40, 0); a_.set_xlim(-30, 30)
        a_.plot([Y_MM[ELEM_COLS[0]], Y_MM[ELEM_COLS[-1]]], [X_MM[ARRAY_ROW]] * 2, "w-", lw=3)
    ey = Y_MM[ELEM_COLS]
    a_ = ax[0, 3]
    a_.plot(ey, truth[:, 2], "k-", lw=2.5, label="true bone thickness")
    a_.plot(ey, truth[:, 3], "k--", lw=1.2, label="true, travel-time equivalent")
    a_.plot(ey, est[f2][0][:, 2], "o", ms=3.5, color="#d0632b", label=f"{f2/1e6:.1f} MHz echo estimate")
    a_.plot(ey, est[f1][0][:, 3], "s", ms=3, mfc="none", color="#3a7bd5", label=f"{f1/1e3:.0f} kHz raw pick (not used)")
    a_.axhline(AVERAGE_BONE_MM, color="#3a7bd5", lw=1, ls=":", label=f"{f1/1e3:.0f} kHz: assumed average")
    a_.set_xlabel("element position (mm)"); a_.set_ylabel("bone thickness (mm)"); a_.legend(fontsize=8)
    a_.set_title("Bone thickness under each element")
    i_mid = N_ELEMENTS // 2
    tt = np.arange(est[f2][2].shape[1]) * DT * 1e6
    show = [("oracle_TR", "Focus with true skull (CT)"), (f"echo{f2/1e3:.0f}_TR", f"Focus with {f2/1e6:.1f} MHz echo skull"),
            (f"echo{f1/1e3:.0f}_TR", f"Focus with {f1/1e3:.0f} kHz echo skull"), ("naive", "Naive (skull ignored)")]
    vmax = pW[TARGET]
    for a_, (k, title) in zip(ax[1], show):
        r = [x for x in rows if x["method"] == k][0]
        a_.imshow(fields[k] / vmax, extent=ext, cmap="inferno", vmin=0, vmax=0.7)
        a_.contour(Y_MM, X_MM, np.isin(g, BONE).astype(float), levels=[0.5], colors="cyan", linewidths=0.6)
        a_.plot(Y_MM[TARGET[1]], X_MM[TARGET[0]], "c+", ms=12)
        a_.set_title(f"{title}\n{r['pressure_at_target_pct_of_water']:.0f}% at target, miss {r['focus_shift_mm']:.1f} mm", fontsize=10)
        a_.set_xlabel("lateral (mm)"); a_.set_ylabel("depth (mm)")
    fig.suptitle(f"Day 13 | {tag} | the array maps the skull with echoes, then focuses with that map", y=1.0)
    fig.tight_layout(); fig.savefig(OUT_DIR / f"{tag}.png", dpi=130, bbox_inches="tight"); plt.close(fig)


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    cbone = None
    if "--cbone" in sys.argv: cbone = float(sys.argv[sys.argv.index("--cbone") + 1])
    names = args or sorted(p.name.replace("_slice.npy", "") for p in SLICE_DIR.glob("ernie_f0500kHz_*_slice.npy")
                           if "allcompact" not in p.name)
    for n in names:
        process(n, cbone)
