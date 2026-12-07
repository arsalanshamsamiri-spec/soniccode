"""
Retunify tuning -> autonomic state -> EEG model.
-------------------------------------------------
A three-stage, deliberately small model:

  Stage A  stimulus     : tuning frequency f (Hz for A4)  ->  pitch offset  c(f) = 1200*log2(f/440)  [cents]
  Stage B  latent state : relaxation shift  z(f) = -kappa * tanh(c(f)/c0)       [population, monotone-saturating, "M1"]
                          z_i(f) = A_i*exp(-(c-mu_i)^2/(2 w^2)) - A_i*exp(-mu_i^2/(2 w^2))   [individual, peaked, "M2"]
  Stage C  biomarkers   : dHR = a_HR*z,  dResp = a_R*z,  dEmotion = a_E*z    (loadings fitted to the N=50 data)
  Stage D  EEG          : ln(P_b(f)/P_b(440)) = beta_b * z(f)   for band b in {theta, alpha, beta, gamma}
                          IAF(f) - IAF(440)   = eta * z(f)
                          Coh_alpha(f) - Coh_alpha(440) = rho * z(f)
z is measured in units of the standardised relaxation composite (mean of z-scored -dHR, -dResp, +dEmotion).
Everything in Stage D is a literature-informed PRIOR, not a fitted quantity: no EEG was recorded in the study.
"""
from dataclasses import dataclass, field, asdict
import numpy as np

CENTS_432 = 1200 * np.log2(432 / 440)          # -31.77 cents

def cents(f):
    return 1200 * np.log2(np.asarray(f, float) / 440.0)

@dataclass
class Params:
    # Stage B (population). kappa is fitted so that z(432) equals the observed composite difference.
    z_obs_432: float = 0.857       # observed relaxation-composite difference, 432 - 440 (from analysis/summary.json)
    c0: float = 50.0               # saturation scale in cents (assumed; identified only by a multi-frequency sweep)
    # Stage C loadings (fitted = observed mean difference / z_obs_432)
    a_HR: float = -0.76 / 0.857    # bpm per unit z
    a_Resp: float = -0.98 / 0.857  # breaths/min per unit z
    a_Emo: float = 1.20 / 0.857    # Likert points per unit z
    g_Mem: float = 3.96 / 0.857    # memory points per unit z (GROUP-level only; within-person r ~ 0)
    # Stage D priors: mean and sd of each coupling (per unit z). Literature-informed assumptions.
    beta: dict = field(default_factory=lambda: {
        "theta": (0.08, 0.05), "alpha": (0.22, 0.08), "beta": (-0.12, 0.06), "gamma": (-0.05, 0.05)})
    eta_iaf: tuple = (-0.15, 0.10)     # Hz per unit z
    rho_coh: tuple = (0.04, 0.02)      # absolute coherence per unit z
    # Stage B individual (M2) population distribution
    mu_mean: float = -32.0; mu_sd: float = 20.0      # preferred offset (cents)
    A_mean: float = 0.35; A_sd: float = 0.10        # peak alpha log-gain at the preferred offset
    w: float = 30.0                                  # width of the preference bump (cents)

    @property
    def kappa(self):
        return self.z_obs_432 / np.tanh(-CENTS_432 / self.c0)

    @property
    def slope_linear(self):   # small-shift linearisation, z per cent
        return -self.z_obs_432 / CENTS_432

P = Params()

# ----------------------------------------------------------------------------- Stage B
def z_population(f, p=P):
    """M1: monotone-saturating relaxation shift versus 440 Hz (composite SD units)."""
    return -p.kappa * np.tanh(cents(f) / p.c0)

def z_individual(f, mu_i, A_i, p=P):
    """M2: peaked individual response, expressed relative to 440 Hz so z_i(440)=0."""
    c = cents(f)
    bump = lambda cc: A_i * np.exp(-(cc - mu_i) ** 2 / (2 * p.w ** 2))
    return bump(c) - bump(0.0)

# ----------------------------------------------------------------------------- Stage C
def biomarkers(z, p=P):
    return {"dHR_bpm": p.a_HR * z, "dResp_per_min": p.a_Resp * z, "dEmotion_likert": p.a_Emo * z, "dMemory_points_group": p.g_Mem * z}

# ----------------------------------------------------------------------------- Stage D
def eeg_point(z, p=P):
    """Point prediction (prior means) of EEG changes relative to 440 Hz."""
    out = {f"{b}_power_ratio": np.exp(m * z) for b, (m, s) in p.beta.items()}
    out["alpha_beta_ratio_change"] = np.exp((p.beta["alpha"][0] - p.beta["beta"][0]) * z)
    out["iaf_shift_hz"] = p.eta_iaf[0] * z
    out["alpha_coherence_shift"] = p.rho_coh[0] * z
    return out

def eeg_monte_carlo(f, n=20000, p=P, seed=1):
    """Propagate prior uncertainty in the couplings and in c0 to the alpha-power prediction. Returns % change quantiles."""
    rng = np.random.default_rng(seed)
    f = np.atleast_1d(f)
    c0 = rng.lognormal(np.log(p.c0), 0.35, n)                  # c0 uncertain by roughly x/÷ 1.4
    kappa = p.z_obs_432 / np.tanh(-CENTS_432 / c0)
    z = -kappa[:, None] * np.tanh(cents(f)[None, :] / c0[:, None])
    res = {}
    for b, (m, s) in p.beta.items():
        beta = rng.normal(m, s, n)[:, None]
        pct = 100 * (np.exp(beta * z) - 1)
        res[b] = {q: np.percentile(pct, q, axis=0) for q in (5, 25, 50, 75, 95)}
    return res

# ----------------------------------------------------------------------------- Stage E: individual calibration (the app)
class Calibrator:
    """
    Bayesian grid calibration of one listener's M2 curve from EEG alpha readings.
    Observation: y_t = G0 + z_i(f_t) + noise,  noise ~ N(0, sigma_y)   (y = ln alpha power relative to silence)
    Unknowns: mu_i (preferred offset, cents), A_i (bump height), G0 (baseline offset). w fixed.
    Next frequency chosen by Thompson sampling inside [f_lo, f_hi].
    """
    def __init__(self, p=P, f_lo=415, f_hi=450, sigma_y=0.12, seed=0):
        self.p, self.sigma_y = p, sigma_y
        self.rng = np.random.default_rng(seed)
        self.mu_grid = np.linspace(-110, 50, 65)
        self.A_grid = np.linspace(0.05, 0.7, 14)
        self.G0_grid = np.linspace(-0.2, 0.4, 13)
        M, A, G = np.meshgrid(self.mu_grid, self.A_grid, self.G0_grid, indexing="ij")
        self.M, self.A, self.G = M.ravel(), A.ravel(), G.ravel()
        lp = -0.5 * ((self.M - p.mu_mean) / p.mu_sd) ** 2 - 0.5 * ((self.A - p.A_mean) / p.A_sd) ** 2 - 0.5 * ((self.G - 0.1) / 0.15) ** 2
        self.logpost = lp
        self.f_cand = np.arange(f_lo, f_hi + 0.5, 1.0)
        self.history = []

    def predict(self, f, M=None, A=None, G=None):
        M = self.M if M is None else M; A = self.A if A is None else A; G = self.G if G is None else G
        return G + z_individual(f, M, A, self.p)

    def next_frequency(self):
        w = np.exp(self.logpost - self.logpost.max()); w /= w.sum()
        k = self.rng.choice(len(w), p=w)                       # Thompson sample
        pred = self.predict(self.f_cand, self.M[k], self.A[k], self.G[k])
        return float(self.f_cand[np.argmax(pred)])

    def update(self, f, y):
        self.logpost += -0.5 * ((y - self.predict(f)) / self.sigma_y) ** 2
        self.history.append((f, y))

    def recommend(self):
        w = np.exp(self.logpost - self.logpost.max()); w /= w.sum()
        pm = (w[:, None] * self.predict(self.f_cand[None, :], self.M[:, None], self.A[:, None], self.G[:, None])).sum(0)
        return float(self.f_cand[np.argmax(pm)]), pm

def params_dict(p=P):
    d = asdict(p); d["kappa_fitted"] = float(p.kappa); d["slope_linear_z_per_cent"] = float(p.slope_linear); d["cents_432"] = float(CENTS_432)
    return d
