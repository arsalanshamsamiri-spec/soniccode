# Day 15 overnight push: CT-free skull mapping from the helmet's own echoes

## Goal
Make echo-based focusing beat **naive** focusing (skull ignored) by a clear margin on held-out ernie slices.
Metric: pressure at the 45 mm target as % of water-only (500 kHz, 64-element 48 mm array), from `common.evaluate(g, phases)`.

Known numbers (Day 13/14, 6 original slices): naive 30.9% mean, Day 14 learned thickness -> layered model 28.1%,
layered model with PERFECT thickness 38.6%, CT skull model 44.1%, full truth 44.6%.
Day 14 thickness error 1.2 mm MAE; Day 13 tolerance test says ~0.5 mm is needed. 1 mm of bone ~ 56 deg of phase at 500 kHz.
Even perfect per-element thickness in the one-layer model caps at 25-31% on the straight slices vs 29-43% for CT.
Read `skull_echo.py` (Day 13 pipeline), `d14_dataset.py`, `d14_train.py` (Day 14), and `common.py` (shared bench) first.

## Rules (everyone)
1. **Test set** = `common.TEST` (12 occipital ernie slices; 6 original + 6 new). Never train on them, never tune hyperparameters,
   thresholds, blending weights or model choice on them. Use them only for the final numbers.
2. **Validation** = `common.val_ernie()` (13 ernie slices from the sides/front, also in `data/` as ids from `data_ids("ernie_val")`)
   plus a held-out split of the random skulls. Do model selection there.
3. **Training data**: `data/*.npz` (being generated now by `gen_data.py`; ~280 files when done, ~2 per minute; ernie first, then thick/random interleaved. Steered pings are added to a subset later: check `'echo_bbp12' in d`).
   Each file: `g` (160x256 labels), `truth` (64x4: water gap, soft, bone run, travel-time-equivalent bone, mm),
   `echo_pw1200`, `echo_bb0` (+ `echo_bbm12`, `echo_bbp12` on some) (64 x 1712 each, dt = common.DT = 32 ns),
   `oracle` (64 TR phases at 500 kHz through the true skull, radians). Use `common.data_ids(kind)` / `common.load(id)`.
   Ids `p0..p199` (fewer at first) = Day 14 random skulls, `p1000..p1159` (fewer at first) = new THICK skulls (5-18 mm), `e<z>_<ang>` = ernie away from the occiput.
4. **Test echoes**: `common.test_echoes(z, ang, ping_kind)` (cached in `cache/`). Baselines: `results/baselines.csv`
   (naive, oracle, ct, layered_true for all 12 TEST slices) and `common.baseline_phases(z, ang)`.
5. **Compute is the scarcest resource.** The Mac is CPU-bound: every 2D k-Wave sim costs ~8 s of WHOLE-MACHINE time
   no matter how you parallelise (measured), and the dataset generation already uses half the machine until ~22:00.
   Stay inside the sim budget in your task. Prefer ideas that need few sims; GPU (MPS) work in PyTorch does not compete with sims.
   Details (8 GB M2, 4 performance + 4 efficiency cores, shared with ~6 other agents). Run sims via `./run.sh script.py` from `echo_lab/`
   (sets OMP_NUM_THREADS=2). **At most 2 concurrent k-Wave processes per agent**, at most ~1.5 GB RAM per process.
   One 2D sim takes ~40-80 s wall time under load. Sims in the 256x256 focusing grid (tr_phases, fire/evaluate) cost about the same. PyTorch with MPS (Apple GPU) is installed for training; keep batch memory < 1.5 GB.
   Do not install packages system-wide; `../.venv/bin/pip install` into the venv is OK if really needed.
6. **Files**: work only inside your own folder `echo_lab/<your_folder>/`. Do NOT edit `common.py`, `skull_echo.py`,
   `gen_data.py`, `../kwave_fast.py`, or anything outside `echo_lab/`. Copy and modify if you need changes.
7. **Outputs** (required):
   - `results/<your_folder>_test.csv` via `common.write_rows("<your_folder>_test", rows)` with columns
     `slice, method, at_target_pct, peak_pct, shift_mm` (+ any extra, e.g. `thickness_mae_mm`). One row per TEST slice per method.
   - `<your_folder>/test_phases.npz`: key `<method>__<slice_name>` -> 64 predicted phases (radians) for every TEST slice,
     and if you have them `<method>__val__<id>` for the validation slices (for later ensembling).
   - `<your_folder>/REPORT.md`: what you tried, the table (per slice + mean over the 12 vs naive, CT, oracle), what failed, caveats. Be honest;
     negative results are valuable. Figures as PNG in your folder (one clear summary figure, slide quality, readable labels).
8. Report back in under 300 words: best method, its mean over the 12 test slices vs naive, # of slices it beats naive,
   and where the files are.
