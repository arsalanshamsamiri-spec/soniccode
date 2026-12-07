"""
SONIC-EEG Day 14 (part 1): build a training set for a LEARNED skull-echo estimator.

Day 13 showed that a hand-written echo picker gets bone thickness wrong by 2-3 mm, and
focusing needs about 0.5 mm. Tian et al. 2024 (IEEE TUFFC) reached 0.15 mm with a model
trained on simulated pulse-echo data. Here we do the same, computer only:

  1. Make many RANDOM 2D skulls (procedural: curved/tilted scalp, outer table, diploe,
     inner table, dura, CSF, grey/white matter, with smooth random variation and
     optional 1 mm "MRI staircase" edges). None of them is ernie.
  2. Ping each one with the 1.2 MHz plane-wave ping from Day 13 (same array, same
     k-Wave settings) and record the echo on all 64 elements.
  3. Save echoes + the true layers under every element.
  4. Ping the six real ernie slices the same way. They are ONLY used as the test set.

The grid is cropped to 160 rows (48 mm deep) and the recording to 55 us, which still
covers the deepest inner-skull echo in every ernie slice (33 mm below the array) and
makes each simulation ~2.5x faster than Day 13.

Run:  python 15_learned_echo_dataset.py train 0 200      (random skulls, seeds 0..199)
      python 15_learned_echo_dataset.py test             (the six ernie slices)
Out:  learned_echo/data/*.npz
"""
import sys, time, importlib.util
from pathlib import Path
import numpy as np
from scipy import ndimage

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("echo", HERE / "skull_echo.py")
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
from kwave.kgrid import kWaveGrid
from kwave.ksource import kSource
from kwave.ksensor import kSensor
import sys as _s; _s.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent)); from kwave_fast import kspaceFirstOrder

NXC = 160
TMAX = 55e-6
F_PING = 1.2e6
DATA = HERE / "learned_echo" / "data"; DATA.mkdir(parents=True, exist_ok=True)
NY, DX, AR = m.NY, m.DX, m.ARRAY_ROW


def run_c(c, rho, a, src_mask, src_p, sens_mask, Nt, dt):
    kgrid = kWaveGrid(list(c.shape), [DX, DX]); kgrid.setTime(Nt, dt)
    s = kSource(); s.p_mask = src_mask; s.p = src_p
    sens = kSensor(mask=sens_mask, record=["p"])
    return np.asarray(kspaceFirstOrder(kgrid, m.kw_medium(c, rho, a), s, sens, pml_size=20, quiet=True, backend="fast")["p"])


def echo_cropped(c, rho, a):
    Nt = int(np.ceil(TMAX / m.DT)); t = np.arange(Nt) * m.DT
    t0 = 1.5 / F_PING; sg = 0.6 / F_PING
    p = np.sin(2 * np.pi * F_PING * (t - t0)) * np.exp(-((t - t0) / sg) ** 2)
    mask = np.zeros(c.shape, bool); mask[AR, m.PING_COLS] = True
    rec = run_c(c, rho, a, mask, np.repeat(p[None, :], len(m.PING_COLS), 0), mask, Nt, m.DT)
    if rec.shape[0] != len(m.PING_COLS): rec = rec.T
    idx = m.ELEM_COLS - m.PING_COLS[0]
    return ((rec[idx - 1] + rec[idx] + rec[idx + 1]) / 3).astype(np.float32)


def medium(g):
    c = np.zeros(g.shape); rho = np.zeros(g.shape); a = np.zeros(g.shape)
    for k, (ck, rk, ak) in m.PROPS.items():
        mm = g == k; c[mm], rho[mm], a[mm] = ck, rk, ak
    return c, rho, a


def water_ref():
    p = DATA / "water.npz"
    if p.exists(): return np.load(p)["rec"]
    w = m.ASSUMED["water"]; sh = (NXC, NY)
    rec = echo_cropped(np.full(sh, w[0]), np.full(sh, w[1]), np.full(sh, w[2]))
    np.savez_compressed(p, rec=rec); return rec


# ------------------------------------------------------------- random skulls
Y = m.Y_MM


def smooth_noise(rng, amp, ls):
    n = rng.standard_normal(NY)
    n = ndimage.gaussian_filter1d(n, ls / (DX * 1e3), mode="reflect")
    return amp * n / (n.std() + 1e-12)


def random_skull(seed):
    rng = np.random.default_rng(seed)
    slope = rng.uniform(-0.45, 0.45)                     # up to ~24 deg tilt across the array
    R = rng.uniform(45, 160) * rng.choice([1, 1, 1, -1]) # mostly convex, sometimes saddle/concave
    surf = rng.uniform(2.0, 7.0) + slope * Y + Y ** 2 / (2 * R) + smooth_noise(rng, rng.uniform(0, 1.2), rng.uniform(4, 15))
    surf -= max(0, surf[m.ELEM_COLS].min() - rng.uniform(1.5, 7.0)) if surf[m.ELEM_COLS].min() > 7 else 0
    surf = np.clip(surf, 1.0, None)
    cosang = np.cos(np.arctan(np.gradient(surf, Y)))      # vertical thickness = normal / cos(angle)
    def layer(lo, hi, amp, ls, floor=0.0):
        return np.clip(rng.uniform(lo, hi) + smooth_noise(rng, amp, ls), floor, None) / cosang
    t_scalp = layer(2.5, 7.5, 0.6, 10, 1.5)
    t_out = layer(0.7, 2.6, 0.3, 6, 0.4)
    t_dip = layer(0.0, 7.5, 1.2, 6, 0.0) * (rng.random() > 0.2)
    t_in = layer(0.7, 2.6, 0.3, 6, 0.4)
    t_dura = layer(0.0, 1.2, 0.3, 8, 0.0) * (rng.random() > 0.4)
    t_csf = layer(0.4, 4.0, 0.8, 8, 0.2)
    t_grey = layer(1.5, 4.0, 1.5, 3, 0.8)
    bounds = np.cumsum(np.stack([surf, t_scalp, t_out, t_dip, t_in, t_dura, t_csf, t_grey]), 0)   # mm below array
    if rng.random() < 0.5:                               # MRI-like 0.9-1.2 mm staircase edges
        q = rng.uniform(0.9, 1.2); bounds = np.round(bounds / q) * q
        bounds = np.maximum.accumulate(bounds, 0)
    labs = [0, 5, 7, 8 if rng.random() > 0.25 else 7, 7, 9, 3, 2, 1]
    if rng.random() < 0.3: labs[2] = 4
    depth = (np.arange(NXC) - AR)[:, None] * DX * 1e3
    g = np.full((NXC, NY), labs[-1], np.uint8)
    for k in range(len(bounds) - 1, -1, -1):
        g[depth < bounds[k][None, :]] = labs[k]
    g[:AR + 1] = 0
    # diploe islands / compact bridges, so the spongy layer is not a perfect band
    if rng.random() < 0.6:
        isl = ndimage.gaussian_filter(rng.standard_normal((NXC, NY)), rng.uniform(2, 5)) > rng.uniform(0.15, 0.35) * 0.1
        bone = np.isin(g, [7, 8, 4]); inner = ndimage.binary_erosion(bone, iterations=3)
        flip = inner & isl
        g[flip & (g == 8)] = labs[2]; g[flip & (g != 8) & (rng.random(g.shape) < 0.0)] = 8
    return g


def simulate(g, water):
    c, rho, a = medium(g)
    return echo_cropped(c, rho, a) - water


if __name__ == "__main__":
    mode = sys.argv[1]
    water = water_ref()
    if mode == "train":
        for seed in range(int(sys.argv[2]), int(sys.argv[3])):
            out = DATA / f"train_{seed:04d}.npz"
            if out.exists(): continue
            t0 = time.time(); g = random_skull(seed)
            np.savez_compressed(out, echo=simulate(g, water), truth=m.true_layers(g), g=g)
            print(f"train {seed} {time.time()-t0:.0f} s", flush=True)
    else:
        names = sys.argv[2:] or sorted(p.name.replace("_slice.npy", "") for p in m.SLICE_DIR.glob("ernie_f0500kHz_*_slice.npy") if "allcompact" not in p.name)
        for n in names:
            out = DATA / f"test_{n}.npz"
            if out.exists(): continue
            g = np.load(m.SLICE_DIR / f"{n}_slice.npy")
            t0 = time.time()
            np.savez_compressed(out, echo=simulate(g[:NXC].astype(np.uint8), water), truth=m.true_layers(g), g=g[:NXC])
            print(f"test {n} {time.time()-t0:.0f} s", flush=True)
