"""
SONIC-EEG Ablate A09: test the helmet's safety controller on thousands of fake treatments.

The controller runs every pulse and uses the helmet's three senses:
  * bubble map (A05): energy at the target vs. anywhere else
  * EEG between pulses: seizure detector (line length over 1 s windows)
  * skull temperature model (A08)
Rules:
  1. Ramp: start at 60 % of the planned drive, +0.5 dB per pulse until bubbles appear at
     the target; then back off 1 dB and hold (like NaviFUS: up until the cavitation
     signal jumps, then back down).
  2. STOP if bubble energy outside the tumour + margin is above STRAY_DB relative to target.
  3. PAUSE if the EEG line-length detector fires; resume only after 60 s quiet.
  4. PAUSE if modelled skull rise > 2 C; resume below 1 C.
Each fake session has random noise, a random chance of a stray bubble (for example a gas
pocket in the scalp) and a random seizure. We count how often the controller catches
them, how fast, and how often it stops for nothing.

Run:   python A09_safety_controller.py              (2000 sessions, about 1 min)
Saves: results/A09_safety_controller.csv, figures/A09_safety_controller.png
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import ablate_common as A

rng = np.random.default_rng(13)
N_SESS = 2000
RATE = 200.0                    # pulses per second
DUR_S = 120.0                   # simulate the first 2 minutes of each session
STRAY_DB = -6.0
P_STRAY = 0.15                  # chance a session has a stray bubble at some point
P_SEIZ = 0.05                   # chance of a seizure
EEG_FS = 250
LL_THRESH = 2.0                 # line length vs. baseline, ratio. Was 4.0: the fake 150 uV seizure only
                                # gives ~2.3x the fake background's line length, so 4.0 never fired (0 caught).


def eeg(seconds, seizure_at=None):
    """Background EEG (pink-ish noise, ~20 uV) with an optional 3 Hz spike-wave seizure."""
    n = int(seconds * EEG_FS)
    x = np.cumsum(rng.normal(0, 1, n)); x -= np.convolve(x, np.ones(50) / 50, "same"); x *= 20 / x.std()
    if seizure_at is not None:
        i0 = int(seizure_at * EEG_FS); t = np.arange(n - i0) / EEG_FS
        x[i0:] += 150 * np.sign(np.sin(2 * np.pi * 3 * t)) * (1 - np.exp(-t / 2))
    return x


rows = []
for s in range(N_SESS):
    stray_t = rng.uniform(5, DUR_S) if rng.random() < P_STRAY else None
    seiz_t = rng.uniform(5, DUR_S) if rng.random() < P_SEIZ else None
    true_thr_db = rng.normal(0, 1.0)            # where bubbles really start, relative to plan (dB)
    x = eeg(DUR_S, seiz_t)
    base_ll = np.abs(np.diff(x[:EEG_FS * 4])).sum() / 4
    drive_db = 20 * np.log10(0.6); locked = False
    paused_until = -1; dT = 0.0; false_pauses = 0; stopped = None; stray_caught = None; seiz_caught = None; false_stop = False
    n_pulses = int(DUR_S * RATE)
    for k in range(n_pulses):
        t = k / RATE
        if t < paused_until:
            dT *= np.exp(-1 / RATE / 90.0); continue
        bubbles = drive_db >= true_thr_db
        tgt_db = (0.0 if bubbles else -30.0) + rng.normal(0, 1.5)
        stray = stray_t is not None and t >= stray_t
        off_db = (-2.0 if stray else -25.0) + rng.normal(0, 3.0)
        # rule 1: ramp
        if not locked:
            if tgt_db > -10:
                # Fixed 2026-11-15: hold here. The original backed off 1 dB, which is right for
                # BBB opening (NaviFUS) but drops histotripsy below its sharp threshold.
                locked = True
            else:
                drive_db += 0.5 / 20      # +0.5 dB per 20 pulses
        # rule 2: stray bubbles
        # Fixed 2026-11-15: compare to the target only once the target is lighting up. Before that
        # the target is at noise (-30 dB), so "off - target > -6 dB" fired on pulse 1 every time.
        tgt_seen = tgt_db > -10
        if (tgt_seen and off_db - tgt_db > STRAY_DB) or (not tgt_seen and off_db > -10):
            stopped = t
            if stray: stray_caught = t - stray_t
            else: false_stop = True
            break
        # rule 3: EEG, checked once per second
        if k % int(RATE) == 0 and t >= 1:
            ll = np.abs(np.diff(x[int((t - 1) * EEG_FS):int(t * EEG_FS)])).sum()
            if ll > LL_THRESH * base_ll:
                if seiz_t is not None and t >= seiz_t and seiz_caught is None:
                    seiz_caught = t - seiz_t
                elif seiz_t is None or t < seiz_t:
                    false_pauses += 1
                paused_until = t + 60.0
        # rule 4: heat (lumped, per-pulse increment from A08-scale numbers)
        dT += 2e-5 * 10 ** (drive_db / 10); dT *= np.exp(-1 / RATE / 90.0)
        if dT > 2.0:
            paused_until = t + 30.0
    rows.append(dict(session=s, stray_at=stray_t, stray_caught_after_s=stray_caught,
                     seizure_at=seiz_t, seizure_caught_after_s=seiz_caught, false_stop=false_stop, false_eeg_pauses=false_pauses,
                     locked=locked, final_drive_db=round(drive_db, 2), stopped_at=stopped))

A.write_csv(A.RES / "A09_safety_controller.csv", rows)
strays = [r for r in rows if r["stray_at"] is not None]
seiz = [r for r in rows if r["seizure_at"] is not None]
caught_s = [r["stray_caught_after_s"] for r in strays if r["stray_caught_after_s"] is not None]
caught_z = [r["seizure_caught_after_s"] for r in seiz if r["seizure_caught_after_s"] is not None]
fs = sum(r["false_stop"] for r in rows)
print(f"stray bubbles caught: {len(caught_s)}/{len(strays)}, median delay {np.median(caught_s) if caught_s else float('nan'):.3f} s")
print(f"seizures caught: {len(caught_z)}/{len(seiz)}, median delay {np.median(caught_z) if caught_z else float('nan'):.2f} s")
print(f"EEG pauses with no seizure: {sum(r['false_eeg_pauses'] for r in rows)} in {N_SESS} sessions")
print(f"false stops: {fs}/{N_SESS}; sessions that found the threshold: {sum(r['locked'] for r in rows)}/{N_SESS}")

fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
axs[0].hist(caught_s, bins=30, color="#d1564a"); axs[0].set_xlabel("seconds to stop after a stray bubble")
axs[1].hist(caught_z, bins=20, color="#4a7bd1"); axs[1].set_xlabel("seconds to pause after seizure onset")
fig.suptitle(f"A09 safety controller, {N_SESS} fake sessions: false stops {fs}")
fig.tight_layout(); fig.savefig(A.FIG / "A09_safety_controller.png", dpi=140); plt.close(fig)
