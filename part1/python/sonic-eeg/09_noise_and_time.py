"""
SONIC-EEG Day 8: how long would you have to record to detect the Day 7 signal?

Day 7 (script 08) gave the acoustoelectric (AE) signal at Oz: about 0.11 nV.
On its own that number means little. Today turns it into a RECORDING TIME by
building a noise budget, then asks how sure we are with a Monte Carlo.

------------------------------------------------------------------------------
THE MATH (all of it is checked numerically in part 4 of this script)
------------------------------------------------------------------------------
Signal. The brain current is a 10 Hz wave q(t) = q0 cos(2 pi f_b t) and the
ultrasound pressure at the focus is P cos(2 pi f0 t). The AE voltage is their
product (Day 7: V_AE = K * sum_k P_k G(r_k).q_k):

    v(t) = A cos(2 pi f_b t) cos(2 pi f0 t)
         = A/2 cos(2 pi (f0 - f_b) t) + A/2 cos(2 pi (f0 + f_b) t)      (1)

so the brain wave appears as two SIDEBANDS next to the 500 kHz carrier.
A = the Day 7 number (the AE amplitude at the moment of peak brain current).

Demodulation (IQ, as in Rintoul et al. 2026). Multiply by 2 cos(2 pi f0 t)
and low-pass filter:

    y(t) = A cos(2 pi f_b t) + n_I(t)                                    (2)

If the noise next to 500 kHz is white with density e_n (V/sqrt(Hz), one-sided),
the in-phase noise n_I has one-sided density 2 e_n^2.

Lock-in at the brain frequency (known frequency and phase, e.g. an SSVEP
from a flickering light):  A_hat = (2/T) * integral of y(t) cos(2 pi f_b t) dt

    Var(A_hat) = 2 e_n^2 / T      ->   SNR = A sqrt(T) / (sqrt(2) e_n)   (3)

    Recording time for a target SNR:   T = 2 (SNR * e_n / A)^2           (4)

(For a steady current instead of a 10 Hz wave, the factor 2 disappears.)

Noise budget, referred to the amplifier input, near 500 kHz:

    e_n^2 = 4 k_B T_body (R1 + R2)          thermal noise of both electrodes
          + e_amp^2                          amplifier voltage noise
          + i_amp^2 (R1^2 + R2^2)            amplifier current noise
          + e_adc^2                          ADC quantisation
          + e_pn^2                           phase noise of the leaked carrier (5)

ADC: full scale must hold the leaked carrier (millivolts!):
    LSB = 2 * FS / 2^bits,   e_adc = (LSB / sqrt(12)) / sqrt(fs / 2)    (6)

Phase noise. The transducer leaks a carrier of amplitude Vc onto the
electrodes (Rintoul measured ~3000 uV). A real oscillator jitters, which
spreads some carrier power to f0 +/- f_b with level L (dBc/Hz). Worst case
(leak in quadrature with the reference):

    e_pn = Vc * 10^(L/20)                                               (7)

If the demodulator uses the SAME oscillator as its reference (coherent), the
jitter mostly cancels; what's left depends on the delay tau between the drive
and the electrodes:

    e_pn,coherent = Vc * 10^(L/20) * |2 sin(pi f_b tau)|                (8)

The fake-sideband trap (2nd-order distortion). If the amplifier (or the
electrode-skin contact) is slightly non-linear, y = x + a2 x^2, the carrier
Vc and the ordinary EEG Ve multiply and land EXACTLY on the AE sidebands:

    A_spur = 2 a2 Vc Ve  =  2 Vc Ve / V_IIP2                            (9)

It looks just like a real AE signal, but it does not move when the focus
moves. That is why focal-specificity tests (moving the focus off the source)
are essential.

Duty cycle. If the beam is on a fraction D of the time (to stay within the
heating limit) and you only record while it is on:  T_wall = T / D.   (10)

------------------------------------------------------------------------------
Run:   ./run.sh 09_noise_and_time.py
Needs: results/day7_vae.csv from script 08 (falls back to the Day 7 Oz numbers).
Saves: results/day8_noise_budget.csv, results/day8_scenarios.csv,
       results/day8_montecarlo.csv, results/day8_sensitivity.csv,
       results/day8_noise_and_time.png
"""
from pathlib import Path
import csv
import numpy as np
import matplotlib, matplotlib.ticker
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import signal, stats

# ================= SETTINGS: change these for your experiments =================
DAY7_RUN = "ernie_f0500kHz_z140_ang00"   # which Day 7 run to use (the Oz slice)
FALLBACK_A_NV = 0.11      # V_AE at Oz [nV] if day7_vae.csv is missing
FALLBACK_P_MPA = 0.40     # peak pressure at the source [MPa] (Day 7 pressure_at_source_MPa) if day7_vae.csv is missing
F_BRAIN = 10.0            # brain-wave frequency [Hz] (SSVEP / alpha)
SNR_TARGET = 3.0          # "detected" means amplitude SNR >= 3
MI_MAX = 1.9              # mechanical index limit (ITRUSST / FDA)

T_BODY = 310.0            # K
R_ELECTRODE = 1000.0      # ohm, each electrode at 500 kHz (placeholder: measure or cite)
E_AMP_NV = 2.0            # amplifier voltage noise [nV/sqrt(Hz)] at 500 kHz (data-sheet value)
I_AMP_PA = 1.0            # amplifier current noise [pA/sqrt(Hz)]
CARRIER_UV = 3000.0       # carrier leaked onto the electrodes [uV] (Rintoul et al. 2026: ~3000 uV)
PHASE_NOISE_DBC = -110.0  # oscillator phase noise at f_b offset [dBc/Hz] (placeholder: data sheet)
DELAY_US = 50.0           # drive-to-electrode delay [us] for the coherent reference
ADC_BITS = 16             # effective bits of the recorder
FS = 2e6                  # recorder sampling rate [Hz] (Rintoul: 2 MHz)
HEADROOM = 4.0            # ADC full scale = HEADROOM x the largest input
EEG_UV = 3.88             # ordinary EEG at Oz [uV] (Day 2), for the distortion trap
V_IIP2 = 10.0             # amplifier 2nd-order intercept [V, input-referred] (placeholder)

N_MC = 20000              # Monte Carlo draws
SEED = 1
# ==============================================================================
kB = 1.380649e-23
HERE = Path(__file__).resolve().parent
RES = HERE / "results"; RES.mkdir(exist_ok=True)
rng = np.random.default_rng(SEED)


# ---------------- 1. read Day 7 ----------------
def read_day7():
    f = RES / "day7_vae.csv"
    if f.exists():
        rows = [r for r in csv.DictReader(open(f)) if r["run"] == DAY7_RUN and r["method"] == "time_reversal"]
        if rows:
            r = rows[-1]                                    # most recent run
            return (float(r["vae_Oz_nV"]) * 1e-9, float(r["pressure_at_source_MPa"]),  # peak in-situ pressure (MI applies to the peak, not the patch average)
                    float(r["frequency_kHz"]) * 1e3, float(r["eeg_Oz_uV"]) * 1e-6, "results/day7_vae.csv")
    print("!! results/day7_vae.csv not found: using the Day 7 numbers typed in SETTINGS")
    return FALLBACK_A_NV * 1e-9, FALLBACK_P_MPA, 500e3, EEG_UV * 1e-6, "SETTINGS fallback"


A0, P0_MPA, F0, VE, SRC = read_day7()
P_MI_MPA = MI_MAX * np.sqrt(F0 / 1e6)                       # MI = P[MPa] / sqrt(f[MHz])
print(f"Day 7 ({SRC}): V_AE at Oz = {A0*1e9:.3f} nV at {P0_MPA:.3f} MPa peak at the source, f0 = {F0/1e3:.0f} kHz")
print(f"Pressure allowed by MI <= {MI_MAX}: {P_MI_MPA:.2f} MPa  (x{P_MI_MPA/P0_MPA:.1f} more signal)")


# ---------------- 2. noise budget ----------------
def budget(R=R_ELECTRODE, e_amp=E_AMP_NV * 1e-9, i_amp=I_AMP_PA * 1e-12, Vc=CARRIER_UV * 1e-6,
           L=PHASE_NOISE_DBC, tau=DELAY_US * 1e-6, bits=ADC_BITS, coherent=True, fb=F_BRAIN):
    th2 = 4 * kB * T_BODY * (2 * R)                                     # eq 5, two electrodes
    amp2 = e_amp**2 + (i_amp**2) * 2 * R**2
    FSin = HEADROOM * (Vc + VE)                                         # eq 6
    lsb = 2 * FSin / 2**bits
    adc2 = (lsb / np.sqrt(12))**2 / (FS / 2)
    pn = Vc * 10**(L / 20)                                              # eq 7
    if coherent:
        pn = pn * np.abs(2 * np.sin(np.pi * fb * tau))                  # eq 8
    pn2 = pn**2
    return dict(thermal=th2, amplifier=amp2, adc=adc2, phase_noise=pn2)


def t_needed(A, e2, sinusoid=True, D=1.0):
    """Eq 4 and 10: recording time [s]."""
    T = (SNR_TARGET**2) * e2 / A**2
    return (2 * T if sinusoid else T) / D


b_coh = budget(coherent=True)
b_clean = budget(coherent=False)
e2_coh = sum(b_coh.values()); e2_clean = sum(b_clean.values())
with open(RES / "day8_noise_budget.csv", "w", newline="") as fh:
    wr = csv.writer(fh); wr.writerow(["term", "coherent_reference_nV_per_rtHz", "separate_reference_nV_per_rtHz"])
    for k in b_coh:
        wr.writerow([k, f"{np.sqrt(b_coh[k])*1e9:.4g}", f"{np.sqrt(b_clean[k])*1e9:.4g}"])
    wr.writerow(["TOTAL", f"{np.sqrt(e2_coh)*1e9:.4g}", f"{np.sqrt(e2_clean)*1e9:.4g}"])
print("\nNoise budget [nV/sqrt(Hz)]      coherent ref   separate ref")
for k in b_coh:
    print(f"  {k:<28}{np.sqrt(b_coh[k])*1e9:>12.3g}{np.sqrt(b_clean[k])*1e9:>15.3g}")
print(f"  {'TOTAL':<28}{np.sqrt(e2_coh)*1e9:>12.3g}{np.sqrt(e2_clean)*1e9:>15.3g}")

A_spur = 2 * (CARRIER_UV * 1e-6) * VE / V_IIP2                          # eq 9
print(f"\nFake sideband from 2nd-order distortion (V_IIP2 = {V_IIP2} V): {A_spur*1e9:.3g} nV "
      f"= {A_spur/A0:.2g} x the real Day 7 signal")


# ---------------- 3. scenarios ----------------
A_mi = A0 * P_MI_MPA / P0_MPA
scen = [
    ("Day 7 pressure, steady current", A0, e2_coh, False, 1.0),
    ("Day 7 pressure, 10 Hz wave", A0, e2_coh, True, 1.0),
    ("MI-limit pressure, 10 Hz wave", A_mi, e2_coh, True, 1.0),
    ("MI-limit, 10 Hz, 10% duty cycle", A_mi, e2_coh, True, 0.10),
    ("MI-limit, 10 Hz, separate reference", A_mi, e2_clean, True, 1.0),
]
rows = []
print("\nRecording time for SNR = 3")
for name, A, e2, sinus, D in scen:
    T = t_needed(A, e2, sinus, D)
    rows.append(dict(scenario=name, signal_nV=round(A * 1e9, 4), noise_nV_rtHz=round(np.sqrt(e2) * 1e9, 3),
                     duty_cycle=D, time_s=round(T, 1), time_h=round(T / 3600, 3)))
    print(f"  {name:<40}{A*1e9:>7.3f} nV  {T/3600:>10.2f} h")
with open(RES / "day8_scenarios.csv", "w", newline="") as fh:
    wr = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); wr.writeheader(); wr.writerows(rows)


# ---------------- 4. numerical checks of the math ----------------
def check_lockin(n_trials=400, T=2.0, fs=2000.0, e_n=4e-9):
    """Eq 3: simulate y = A cos + n_I (one-sided PSD 2 e_n^2) and measure the spread of A_hat."""
    t = np.arange(int(T * fs)) / fs
    ref = np.cos(2 * np.pi * F_BRAIN * t)
    sigma = np.sqrt(2 * e_n**2 * fs / 2)               # white noise with one-sided PSD 2 e_n^2
    est = [(2 / T) * np.sum((1e-9 * ref + rng.normal(0, sigma, t.size)) * ref) / fs for _ in range(n_trials)]
    return np.std(est), np.sqrt(2 * e_n**2 / T)


def check_passband(T=1.0, e_n=4e-9, A=60e-9, Vc=3e-3, L=-100.0, tau=50e-6, coherent=True, seed=0):
    """Full 2 MHz recording: AE sidebands + white noise + leaked carrier with phase noise,
    IQ demodulation, then lock-in. Returns the measured noise density near f_b in the I channel
    (as an equivalent passband e_n) and the recovered amplitude."""
    r = np.random.default_rng(seed)
    n = int(T * FS); t = np.arange(n) / FS
    # phase noise: flat L(f) up to 2 kHz.  S_phi = 2 * 10^(L/10) rad^2/Hz (one-sided)
    fs_lo = 20e3; t_lo = np.arange(int(T * fs_lo) + 10) / fs_lo
    S_phi = 2 * 10**(L / 10)
    phi_lo = r.normal(0, np.sqrt(S_phi * fs_lo / 2), t_lo.size)
    bb, aa = signal.butter(4, 2e3 / (fs_lo / 2)); phi_lo = signal.filtfilt(bb, aa, phi_lo)
    phi = np.interp(t, t_lo, phi_lo); phi_d = np.interp(t - tau, t_lo, phi_lo)
    w0 = 2 * np.pi * F0
    theta = np.pi / 2 + w0 * tau                       # leak in quadrature with the reference (worst case)
    x = (A * np.cos(2 * np.pi * F_BRAIN * t) * np.cos(w0 * t)
         + r.normal(0, np.sqrt(e_n**2 * FS / 2), n)
         + Vc * np.cos(w0 * (t - tau) + phi_d + theta))
    ref = np.cos(w0 * t + (phi if coherent else 0.0))
    y = 2 * x * ref
    y = signal.decimate(signal.decimate(signal.decimate(y, 10, ftype="fir"), 10, ftype="fir"), 10, ftype="fir")
    fs2 = FS / 1000; t2 = np.arange(y.size) / fs2
    y = y - y.mean()                                    # the leaked carrier becomes a DC offset; remove it
    f, S = signal.welch(y, fs2, nperseg=int(fs2 / 4))
    band = (f > 20) & (f < 200)
    e_eq = np.sqrt(np.median(S[band]) / 2)              # I-channel PSD = 2 e^2  ->  equivalent e
    A_hat = (2 / (t2[-1] + 1 / fs2)) * np.sum(y * np.cos(2 * np.pi * F_BRAIN * t2)) / fs2
    return e_eq, A_hat


print("\nChecking the math with simulated recordings ...")
s_meas, s_pred = check_lockin()
print(f"  eq 3, lock-in noise: simulated {s_meas*1e9:.3f} nV, formula {s_pred*1e9:.3f} nV")
chk = []
for coh in (False, True):
    e_eq, A_hat = check_passband(coherent=coh)
    e2_pred = (4e-9)**2 + (3e-3 * 10**(-100 / 20) * (abs(2 * np.sin(np.pi * F_BRAIN * 50e-6)) if coh else 1))**2
    chk.append((coh, e_eq, np.sqrt(e2_pred), A_hat))
    print(f"  2 MHz recording, {'coherent' if coh else 'separate'} reference: noise near 10 Hz "
          f"{e_eq*1e9:.2f} nV/rtHz (eqs 5-8 predict {np.sqrt(e2_pred)*1e9:.2f}); "
          f"recovered A = {A_hat*1e9:.1f} nV (true 60 nV)")


# ---------------- 5. Monte Carlo ----------------
def logu(a, b, n): return np.exp(rng.uniform(np.log(a), np.log(b), n))

mc = dict(
    K_pct_per_MPa=rng.uniform(0.020, 0.050, N_MC),            # Li 2012: 0.034 (saline), 0.041 (heart)
    source_nAm=logu(10, 50, N_MC),                            # Day 2 default 20
    pressure_factor=rng.uniform(0.7, 1.2, N_MC),              # 2D vs 3D, skull model error
    coverage_factor=rng.uniform(0.5, 1.5, N_MC),              # patch size vs focus (PLACEHOLDER: replace with Day 7 sigma runs)
    R_electrode_ohm=logu(300, 3000, N_MC),
    e_amp_nV=rng.uniform(1, 5, N_MC),
    carrier_uV=logu(300, 5000, N_MC),
    phase_noise_dBc=rng.uniform(-130, -90, N_MC),
    delay_us=rng.uniform(10, 100, N_MC),
    adc_bits=rng.integers(14, 25, N_MC),
)
A_mc = (A_mi * (mc["K_pct_per_MPa"] / 0.034) * (mc["source_nAm"] / 20.0)
        * mc["pressure_factor"] * mc["coverage_factor"])
e2_mc = np.zeros(N_MC)
for i in range(N_MC):
    e2_mc[i] = sum(budget(R=mc["R_electrode_ohm"][i], e_amp=mc["e_amp_nV"][i] * 1e-9,
                          Vc=mc["carrier_uV"][i] * 1e-6, L=mc["phase_noise_dBc"][i],
                          tau=mc["delay_us"][i] * 1e-6, bits=int(mc["adc_bits"][i])).values())
T_mc = t_needed(A_mc, e2_mc, sinusoid=True)
pc = np.percentile(T_mc / 3600, [5, 25, 50, 75, 95])
print(f"\nMonte Carlo ({N_MC} draws, MI-limit pressure, 10 Hz wave, coherent reference)")
print(f"  recording time [h]: 5%={pc[0]:.2f}  25%={pc[1]:.2f}  median={pc[2]:.2f}  75%={pc[3]:.2f}  95%={pc[4]:.2f}")
print(f"  chance it takes under 1 hour: {np.mean(T_mc < 3600)*100:.0f}%")
with open(RES / "day8_montecarlo.csv", "w", newline="") as fh:
    keys = list(mc.keys()) + ["signal_nV", "noise_nV_rtHz", "time_h"]
    wr = csv.writer(fh); wr.writerow(keys)
    for i in range(N_MC):
        wr.writerow([f"{mc[k][i]:.5g}" for k in mc] + [f"{A_mc[i]*1e9:.5g}", f"{np.sqrt(e2_mc[i])*1e9:.5g}",
                                                     f"{T_mc[i]/3600:.5g}"])
sens = sorted(((k, stats.spearmanr(mc[k], T_mc)[0]) for k in mc), key=lambda kv: -abs(kv[1]))
with open(RES / "day8_sensitivity.csv", "w", newline="") as fh:
    wr = csv.writer(fh); wr.writerow(["input", "spearman_rho_with_time"])
    for k, rho in sens: wr.writerow([k, f"{rho:.3f}"])
print("  what matters most (rank correlation with recording time):")
for k, rho in sens[:5]:
    print(f"    {k:<18}{rho:+.2f}")


# ---------------- 6. figure ----------------
fig, ax = plt.subplots(1, 4, figsize=(21, 4.8))
names = list(b_coh.keys())
xx = np.arange(len(names))
ax[0].bar(xx - 0.2, [np.sqrt(b_coh[k]) * 1e9 for k in names], 0.4, label="coherent reference")
ax[0].bar(xx + 0.2, [np.sqrt(b_clean[k]) * 1e9 for k in names], 0.4, label="separate reference")
ax[0].set_yscale("log"); ax[0].set_xticks(xx); ax[0].set_xticklabels(names, rotation=20)
ax[0].set_ylabel("nV/sqrt(Hz)"); ax[0].set_title("noise budget near 500 kHz"); ax[0].legend(fontsize=8)

hrs = [r["time_h"] for r in rows]
ax[1].barh([r["scenario"] for r in rows][::-1], hrs[::-1], color="#7b7")
ax[1].set_xscale("log"); ax[1].xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
ax[1].set_xlabel("recording time for SNR = 3 (hours)")
for i, h in enumerate(hrs[::-1]): ax[1].text(h, i, f" {h:.2g} h", va="center", fontsize=8)
ax[1].set_title("scenarios")

ax[2].hist(np.log10(T_mc / 3600), bins=60, color="#88c")
for p, ls in zip(pc[[0, 2, 4]], [":", "-", ":"]): ax[2].axvline(np.log10(p), color="k", ls=ls)
ax[2].set_xlabel("log10(recording time in hours)"); ax[2].set_ylabel("draws")
ax[2].set_title(f"Monte Carlo: median {pc[2]:.2g} h, 90% range {pc[0]:.2g} to {pc[4]:.2g} h")

ks = [k for k, _ in sens][::-1]; rh = [r for _, r in sens][::-1]
ax[3].barh(ks, rh, color=["#d77" if r > 0 else "#7ad" for r in rh])
ax[3].axvline(0, color="k", lw=0.5); ax[3].set_xlabel("rank correlation with recording time")
ax[3].set_title("which uncertain input matters most")
fig.suptitle(f"Day 8 | V_AE = {A0*1e9:.3f} nV at {P0_MPA:.2f} MPa (Day 7) -> {A_mi*1e9:.3f} nV at the MI limit "
             f"({P_MI_MPA:.2f} MPa) | fake sideband from distortion: {A_spur*1e9:.2g} nV", y=1.03)
fig.tight_layout(); fig.savefig(RES / "day8_noise_and_time.png", dpi=140, bbox_inches="tight"); plt.close(fig)
print(f"\nSaved results/day8_*.csv and results/day8_noise_and_time.png")
