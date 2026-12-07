"""Shared training set (Day 15). One file per skull in data/<id>.npz with
   g (160x256 labels), truth (64x4: water gap, soft, bone run, travel-time-equivalent bone; mm),
   echo_<ping> for every ping in common.PINGS (64 x NT_E), oracle (64 TR phases at 500 kHz through the true skull, rad).
IDs: p<seed> procedural Day 14 generator (seed<1000) or THICK generator (seed>=1000); e<z>_<ang> ernie slices away from the occiput.
Run: ./run.sh gen_data.py <worker> <n_workers>"""
import sys, time
from common import *
from scipy import ndimage
import d14_dataset as D14
DATA = HERE / "data"; DATA.mkdir(exist_ok=True)


def thick_skull(seed):
    """Day 14 generator with thicker, more varied bone (inion-like 10-17 mm) and steeper surfaces."""
    rng = np.random.default_rng(seed); Y = m.Y_MM
    sn = lambda amp, ls: D14.smooth_noise(rng, amp, ls)
    slope = rng.uniform(-0.55, 0.55)
    R = rng.uniform(40, 160) * rng.choice([1, 1, 1, -1])
    surf = rng.uniform(2.0, 6.0) + slope * Y + Y ** 2 / (2 * R) + sn(rng.uniform(0, 1.5), rng.uniform(4, 15))
    surf -= max(0, surf[m.ELEM_COLS].min() - rng.uniform(1.5, 6.0)) if surf[m.ELEM_COLS].min() > 6 else 0
    surf = np.clip(surf, 1.0, None)
    cosang = np.cos(np.arctan(np.gradient(surf, Y)))
    def layer(lo, hi, amp, ls, floor=0.0):
        return np.clip(rng.uniform(lo, hi) + sn(amp, ls), floor, None) / cosang
    t_scalp = layer(2.5, 8.0, 0.8, 10, 1.5)
    t_out = layer(1.0, 3.5, 0.4, 6, 0.5)
    t_dip = layer(2.0, 11.0, 2.0, 5, 0.0) * (rng.random() > 0.1)
    t_in = layer(0.8, 3.0, 0.4, 6, 0.5)
    t_dura = layer(0.0, 1.2, 0.3, 8, 0.0) * (rng.random() > 0.4)
    t_csf = layer(0.4, 4.0, 0.8, 8, 0.2)
    t_grey = layer(1.5, 4.0, 1.5, 3, 0.8)
    bounds = np.cumsum(np.stack([surf, t_scalp, t_out, t_dip, t_in, t_dura, t_csf, t_grey]), 0)
    if rng.random() < 0.6:
        q = rng.uniform(0.9, 1.2); bounds = np.maximum.accumulate(np.round(bounds / q) * q, 0)
    labs = [0, 5, 7, 8, 7, 9, 3, 2, 1]
    if rng.random() < 0.3: labs[2] = 4
    depth = (np.arange(NXC) - AR)[:, None] * DX * 1e3
    g = np.full((NXC, NY), labs[-1], np.uint8)
    for k in range(len(bounds) - 1, -1, -1):
        g[depth < bounds[k][None, :]] = labs[k]
    g[:AR + 1] = 0
    if rng.random() < 0.7:     # compact islands inside the diploe
        isl = ndimage.gaussian_filter(rng.standard_normal((NXC, NY)), rng.uniform(1.5, 5)) > rng.uniform(0.01, 0.05)
        g[isl & (g == 8)] = 7
    return g


def ids():
    """priority order (CPU is the bottleneck: ~8 s of machine time per sim): ernie, then thick/random interleaved"""
    out = [f"e{z}_{a}" for z, a in train_ernie()]
    for k in range(120):
        out += [f"p{1000 + k}", f"p{k}"]
    out += [f"p{s}" for s in range(120, 200)] + [f"p{s}" for s in range(1120, 1160)]
    return out


BASE_PINGS = ["pw1200", "bb0"]          # steered pings are added later by add_steered() for a subset


def make(i):
    if i[0] == "p":
        s = int(i[1:]); g = D14.random_skull(s) if s < 1000 else thick_skull(s)
    else:
        z, a = map(int, i[1:].split("_")); g = get_slice(z, a)[:NXC]
    g = np.asarray(g, np.uint8)
    d = dict(g=g, truth=m.true_layers(extend(g)))
    for k in BASE_PINGS: d[f"echo_{k}"] = ping(g, k)
    d["oracle"] = tr_phases_labels(extend(g)) if i[0] == "p" else tr_phases_labels(get_slice(z, a))
    return d


def add_steered(w, n, limit):
    """second pass: add echo_bbm12 / echo_bbp12 to the first `limit` ids"""
    for k, i in enumerate(ids()[:limit]):
        if k % n != w: continue
        f = DATA / f"{i}.npz"
        if not f.exists(): continue
        d = dict(np.load(f))
        if "echo_bbp12" in d: continue
        for p in ("bbm12", "bbp12"): d[f"echo_{p}"] = ping(d["g"], p)
        np.savez_compressed(f.with_suffix(".tmp.npz"), **d); f.with_suffix(".tmp.npz").replace(f)
        print(f"steered {i}", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "steered":
        add_steered(int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])); sys.exit()
    w, n = int(sys.argv[1]), int(sys.argv[2])
    L = ids()
    if w == 0: print(len(L), "skulls total", flush=True)
    for k, i in enumerate(L):
        if k % n != w: continue
        f = DATA / f"{i}.npz"
        if f.exists(): continue
        t0 = time.time(); d = make(i); np.savez_compressed(f, **d)
        print(f"{i} {time.time()-t0:.0f}s", flush=True)
