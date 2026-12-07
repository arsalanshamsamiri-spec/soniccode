# Day 15 skull-echo lab: handoff to the cloud (written 2026-11-18 23:35 PST)

Goal: CT-free skull mapping from the helmet's own echoes that beats **naive** focusing by a clear margin on the
12 held-out ernie test slices. Read `BRIEF.md` (rules) and `common.py` (bench) first. Never train or tune on TEST.

## Restore
1. Unzip all `echo_lab_handoff_*.zip` parts into one folder (they all unpack into `SONIC-EEG/`).
   The original cloud job (`echo_lab_cloud_job.zip`, top of project files) has the same layout; its CLOUD_README.md explains
   the k-Wave setup and the reference check (`reference/p1_mac.npz`). `07_ernie_skull_focus.py` needs `m2m_ernie/`
   (in `science-fair/shared-data/m2m_ernie/`) only to cut NEW slices; all TEST/VAL/train slices are already in `echo_lab/slices/`.
2. `echo_lab/run.sh` is Mac-specific (venv path, DYLD lib path). On Linux: `cd echo_lab; PYTHONPATH=.:.. OMP_NUM_THREADS=2 KWAVE_BACKEND=fast python X.py`.
   The cloud package's `kwave_fast.py` reads KWAVE_BACKEND. Mac copy: unique temp files + num_threads from OMP_NUM_THREADS.
3. Cloud data workers (threads "Generate skull training data" w0/w1) upload more training skulls to
   `science-fair/echo_lab_data/` (p200-599, p1160-1559). Unzip into `echo_lab/data/`.

## Current numbers (at_target % of water, 500 kHz, 12 TEST slices, real k-Wave) -- results/baselines.csv
naive 34.5 | layered model with TRUE Day-13 thickness 43.9 | CT 47.9 | oracle 48.3.
Validation (13 ernie_val slices, GPU reciprocity): naive 39.7 | skull_model with TRUE (d_water, d_soft, d_peq) 48.3 | oracle 51.6.

## What each approach found (folders)
- **skull_model/** (REPORT.md): Day 13's travel-time thickness is the wrong target. Use the PHASE-EQUIVALENT thickness
  d_peq = sum (1/c - 1/1530)/(1/2800 - 1/1530) ~ d_equiv - 0.479 d_diploe. Ceiling with perfect params ~ CT.
  `model.py`: params_from_truth(g), build_medium(params). Reciprocity: at_target = K|sum H_k e^{i phi_k}|, K=0.10831.
- **fwi/** (REPORT.md, GPU_TOOLS.md): FWI is NEGATIVE (val efficiency 0.59 vs naive 0.72): outer surface 1.0 mm OK, thickness no.
  BUT it built a PyTorch MPS k-Wave clone (`solver2.py`, `fwd.py`, `tr.py`, `evalgpu.py`) matching k-Wave (corr >0.99).
  Use `evalgpu.at_target_pct(H_true, phases)` for free validation scoring. On a CUDA box change device "mps" -> "cuda".
- **gpu_synth/**: most promising route. GPU-simulated skulls (`gen.py` -> `synth_shared/gpu_synth/`, params labels)
  + train (`train.py`) a net echo -> (d_water, d_soft, d_peq) and a direct-phase head. r1 (88 skulls): d_peq MAE ~1.9 mm
  (need ~0.5), direct head 0.75-0.815 efficiency vs naive 0.754 on val (noisy). Next steps (its own handoff):
  1. more synthetic data (gen.py, ~40 s/skull on the Mac GPU; much faster on a CUDA GPU), 2. `train.py r2 --epochs 60 --lr 1e-3`,
  3. `final.py predict r2` (picks naive-blend weight on VAL only, writes test_phases.npz), 4. `final.py sim 0 2 <method>` + `sim 1 2 <method>` (k-Wave TEST),
  5. `final.py collect` -> results/gpu_synth_test.csv, 6. REPORT.md + figure.
- **phase_net/**: direct phase learning on k-Wave data + GPU slices (gslices/). Val efficiency so far 0.53-0.63 vs naive 0.70 (val_log.csv): not beating naive yet.
- **thick_net/**: CNN thickness, val d2 MAE 1.39 mm at ep 72 (log_v1.txt) and falling. Should switch target to d_peq.
- **classic/** (REPORT.md): physics-only migration + Helmholtz. TEST partial (4 slices): 14.4/35.0/33.6/33.8 vs naive 23.3/18.4/22.4/49.5 = mixed.
- **threed/**: 3D check of z140_a0: naive 10.3, CT 35.0, oracle 35.8 (3D loses more than 2D; skull correction matters more in 3D).

## Next steps (priority)
1. Scale gpu_synth data generation on a GPU (thousands of skulls; ernie-like augmentation; params labels), train with
   d_peq target + direct phase head, select on VAL with reciprocity, and use the naive-blend "safe" variant.
2. Ensemble (wave 2, not started): combine method phases per slice using `<method>__val__<id>` keys, weights chosen on VAL,
   with fallback to naive. Each folder's `test_phases.npz` follows BRIEF.md.
3. Final: real k-Wave `common.evaluate` on the 12 TEST slices for the 1-2 best methods, write results/<name>_test.csv,
   a Day 15 note for results-notes, and slide-quality figures. Report honestly (negative results included).
4. Independent audit: check that no TEST slice entered training/selection (grep for TEST names in training lists).

Compute notes: one 2D k-Wave sim ~15 s alone on one core pair; the Mac was overloaded (load 50-300) all night.
