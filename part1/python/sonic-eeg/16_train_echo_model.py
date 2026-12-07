"""
SONIC-EEG Day 14 (part 2): train a small model to read bone thickness from the 1.2 MHz echoes.

Input for each element: its own echo plus its 2 neighbours on each side (5 traces), all
aligned to the element's first strong echo (the outer skull surface) and cut to a window
long enough for the deepest inner-table echo. Plus the arrival time of that first echo.
Output: water gap d0, scalp d1 and travel-time-equivalent bone thickness d2 (mm), the
three numbers the Day 13 layered skull model needs.

Training: random skulls only (15_learned_echo_dataset.py), 85/15 split by SKULL for
validation. Test: the six ernie slices, never seen in training.
Models: ridge regression (linear baseline), a small neural network (sklearn MLP) and boosted trees.
Echoes are first Wiener-deconvolved by the known ping (sharper timing; this helped every model).

Run:  python 16_train_echo_model.py [--noise 0.05]
Out:  learned_echo/model.pkl, learned_echo/ernie_estimates.npz, results/day14_thickness.csv,
      learned_echo/day14_thickness.png
"""
import sys, csv, pickle, glob, time, importlib.util
from pathlib import Path
import numpy as np
from scipy.signal import hilbert
from scipy import ndimage
from sklearn.linear_model import RidgeCV
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.multioutput import MultiOutputRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("echo", HERE / "12_skull_echo_mapping.py")
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
LE = HERE / "learned_echo"; DATA = LE / "data"; RES = HERE / "results"
NOISE = float(sys.argv[sys.argv.index("--noise") + 1]) if "--noise" in sys.argv else 0.0
TAG = f"_noise{NOISE:g}" if NOISE else ""
DS = 3                      # 32 ns -> 96 ns samples (10 MHz), plenty for a 1.2 MHz ping
DT = m.DT * DS
PRE, POST = 1.5e-6, 15e-6   # window around the outer-surface echo
NPRE, NPOST = int(PRE / DT), int(POST / DT)
NB = 2                      # neighbours on each side


def deconvolve(e, eps=0.05):
    """Wiener-deconvolve the known 1.5-cycle ping, so each echo becomes a short spike (sharper timing)."""
    n = e.shape[1]; t = np.arange(n) * m.DT; f = 1.2e6; t0 = 1.5 / f
    P = np.fft.rfft(np.sin(2 * np.pi * f * (t - t0)) * np.exp(-((t - t0) / (0.6 / f)) ** 2))
    W = np.conj(P) / (np.abs(P) ** 2 + eps * np.abs(P).max() ** 2)
    return np.fft.irfft(np.fft.rfft(e, axis=1) * W, n, axis=1)


def features(echo, rng=None):
    e = echo.astype(np.float64)
    if rng is not None and NOISE:
        e = e + NOISE * np.abs(e).max() * rng.standard_normal(e.shape)
    e = deconvolve(e)
    e = ndimage.uniform_filter1d(e, DS, axis=1)[:, ::DS]
    env = np.abs(hilbert(e, axis=1))
    n = e.shape[1]; X = []; T = []
    pad = np.pad(e, ((NB, NB), (0, NPOST + NPRE)), mode="edge")
    pad[:, n:] = 0
    for i in range(e.shape[0]):
        t_out = int(np.argmax(env[i] > 0.5 * env[i].max()))
        while t_out + 1 < n and env[i, t_out + 1] > env[i, t_out]: t_out += 1     # top of first strong echo
        s = max(t_out - NPRE, 0)
        w = pad[i:i + 2 * NB + 1, s:s + NPRE + NPOST]
        if w.shape[1] < NPRE + NPOST: w = np.pad(w, ((0, 0), (NPRE + NPOST - w.shape[1], 0)))
        w = w / (np.abs(w[NB]).max() + 1e-30)
        X.append(w.ravel()); T.append(t_out * DT * 1e6)
    return np.column_stack([np.array(X), np.array(T)])


def targets(truth):
    return truth[:, [0, 1, 3]]          # water gap, soft tissue, equivalent bone thickness


def load(pattern, rng=None, mirror=False):
    X, Y, G = [], [], []
    for k, f in enumerate(sorted(glob.glob(str(DATA / pattern)))):
        d = np.load(f); x, y = features(d["echo"], rng), targets(d["truth"])
        X.append(x); Y.append(y); G += [k] * len(y)
        if mirror:                                   # the same skull seen left-right flipped
            X.append(features(d["echo"][::-1], rng)); Y.append(y[::-1]); G += [k] * len(y)
    return np.vstack(X), np.vstack(Y), np.array(G)


def smooth(pred):
    out = pred.copy()
    out[:, :] = ndimage.median_filter(pred, size=(5, 1), mode="nearest")
    return out


if __name__ == "__main__":
    t0 = time.time(); rng = np.random.default_rng(0)
    X, Y, G = load("train_*.npz", rng, mirror=True)
    nsk = G.max() + 1; val = G >= int(0.85 * nsk)
    print(f"{nsk} training skulls, {len(Y)} element echoes ({(~val).sum()} train / {val.sum()} val), {X.shape[1]} features", flush=True)
    sc = StandardScaler().fit(X[~val]); Xs = sc.transform(X)
    ys = Y[~val].std(0); ym = Y[~val].mean(0)
    models = {"ridge": RidgeCV(alphas=np.logspace(-1, 4, 12)),
              "mlp": MLPRegressor(hidden_layer_sizes=(256, 128), alpha=1e-2, max_iter=300, early_stopping=True,
                                  n_iter_no_change=20, random_state=0),
              "trees": MultiOutputRegressor(HistGradientBoostingRegressor(max_iter=400, learning_rate=0.08, random_state=0))}
    rows = []
    for name, mdl in models.items():
        mdl.fit(Xs[~val], (Y[~val] - ym) / ys)
        pv = mdl.predict(Xs[val]) * ys + ym
        mae = np.abs(pv - Y[val]).mean(0)
        print(f"{name}: validation MAE water {mae[0]:.2f}  scalp {mae[1]:.2f}  thickness {mae[2]:.2f} mm ({time.time()-t0:.0f} s)", flush=True)
        rows.append(dict(model=name, set="validation (random skulls)", run="all", noise=NOISE,
                         outer_surface_mae_mm=round(np.abs(pv[:, 0] + pv[:, 1] - Y[val, 0] - Y[val, 1]).mean(), 2),
                         thickness_mae_mm=round(mae[2], 2), thickness_rms_mm=round(np.sqrt(((pv[:, 2] - Y[val, 2]) ** 2).mean()), 2),
                         thickness_bias_mm=round((pv[:, 2] - Y[val, 2]).mean(), 2)))
    # ---- test on ernie
    est = {}
    for f in sorted(glob.glob(str(DATA / "test_*.npz"))):
        run = Path(f).stem.replace("test_", ""); d = np.load(f)
        xt = sc.transform(features(d["echo"], np.random.default_rng(1)))
        yt = targets(d["truth"])
        for name, mdl in models.items():
            p = smooth(mdl.predict(xt) * ys + ym); p[:, :2] = np.clip(p[:, :2], 0, None); p[:, 2] = np.clip(p[:, 2], 1.0, None)
            err = p[:, 2] - yt[:, 2]; eo = p[:, 0] + p[:, 1] - yt[:, 0] - yt[:, 1]
            rows.append(dict(model=name, set="test (ernie)", run=run, noise=NOISE,
                             outer_surface_mae_mm=round(np.abs(eo).mean(), 2), thickness_mae_mm=round(np.abs(err).mean(), 2),
                             thickness_rms_mm=round(np.sqrt((err ** 2).mean()), 2), thickness_bias_mm=round(err.mean(), 2)))
            est[f"{run}__{name}"] = p
        est[f"{run}__truth"] = yt
        print(run, [(r["model"], r["thickness_mae_mm"], r["thickness_rms_mm"]) for r in rows[-3:]], flush=True)
    for name in models:
        sub = [r for r in rows if r["model"] == name and r["set"].startswith("test")]
        rows.append(dict(model=name, set="test (ernie)", run="mean of 6", noise=NOISE,
                         outer_surface_mae_mm=round(np.mean([r["outer_surface_mae_mm"] for r in sub]), 2),
                         thickness_mae_mm=round(np.mean([r["thickness_mae_mm"] for r in sub]), 2),
                         thickness_rms_mm=round(np.mean([r["thickness_rms_mm"] for r in sub]), 2),
                         thickness_bias_mm=round(np.mean([r["thickness_bias_mm"] for r in sub]), 2)))
    with open(RES / f"day14_thickness{TAG}.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
    np.savez_compressed(LE / f"ernie_estimates{TAG}.npz", **est)
    with open(LE / f"model{TAG}.pkl", "wb") as fh: pickle.dump(dict(scaler=sc, models=models, ym=ym, ys=ys), fh)
    # ---- picture
    runs = sorted({k.split("__")[0] for k in est})
    d13 = {Path(f).stem.replace("_estimate", ""): np.load(f) for f in glob.glob(str(HERE / "echo_map" / "*_estimate.npz"))}
    fig, ax = plt.subplots(2, 3, figsize=(17, 8.5)); ey = m.Y_MM[m.ELEM_COLS]
    for a_, run in zip(ax.flat, runs):
        a_.plot(ey, est[f"{run}__truth"][:, 2], "k-", lw=2.5, label="true (travel-time equivalent)")
        if run in d13: a_.plot(ey, d13[run]["est_1200k"][:, 2], "s", ms=3, mfc="none", color="#999999", label="Day 13 hand-written picker")
        a_.plot(ey, est[f"{run}__ridge"][:, 2], "-", lw=1, color="#3a7bd5", label="linear model")
        a_.plot(ey, est[f"{run}__mlp"][:, 2], "^", ms=3, color="#2a9d55", label="neural network")
        a_.plot(ey, est[f"{run}__trees"][:, 2], "o", ms=3.5, color="#d0632b", label="boosted trees (best)")
        r = [x for x in rows if x["run"] == run and x["model"] == "trees"][0]
        a_.set_title(f"{run.replace('ernie_f0500kHz_', '')}: best model error {r['thickness_mae_mm']:.2f} mm (MAE)", fontsize=10)
        a_.set_xlabel("element position (mm)"); a_.set_ylabel("bone thickness (mm)")
    ax[0, 0].legend(fontsize=8)
    fig.suptitle(f"Day 14 | bone thickness read from 1.2 MHz echoes by a model trained only on random skulls{' (noise %g)' % NOISE if NOISE else ''}")
    fig.tight_layout(); fig.savefig(LE / f"day14_thickness{TAG}.png", dpi=130); plt.close(fig)
    print("done", time.time() - t0)
