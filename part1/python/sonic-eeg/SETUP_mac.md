# SONIC-EEG on this Mac

Everything lives in this folder (about 0.7 GB). Nothing was installed system-wide.

| Folder / file | What it is |
|---|---|
| `.venv/` | Python 3.10 environment: numpy, scipy, matplotlib, pandas, nibabel, mne, k-wave-python, certifi |
| `tools/kwave-libs/` | FFTW, HDF5 and OpenMP libraries (from conda-forge) for k-Wave's compiled engine |
| `tools/bin/micromamba` | the small installer used to get those libraries |
| `data/m2m_ernie/` | only `final_tissues.nii.gz` + its label table from the SimNIBS ernie example (1 MB, not the 1.1 GB zip) |
| `m2m_ernie` | shortcut to `data/m2m_ernie`, so the scripts find it by default |
| `kwave_fast.py` | wrapper that runs k-Wave's compiled C++ engine and returns results in the same layout as the Python engine |
| `originals/` | scripts 02, 04, 07 before they were switched to the fast engine |
| `reference_results/` | the earlier Day 4 sweep CSV, for comparison |
| `run.sh` | runs a script with the right settings (certificates + library path) |

## Running

Always use `./run.sh` instead of `python`:

```bash
./run.sh 01_eeg_dipole.py
./run.sh 02_focus_through_skull.py
./run.sh 03_sweep_dipole.py
./run.sh 04_sweep_focus.py          # all 32 runs, about 1 hour
./run.sh 04_sweep_focus.py 0:4      # just some runs
./run.sh 05_analyze_day4.py         # needs results/day4_sweep.csv from 04
./run.sh 06_look_at_ernie.py m2m_ernie
./run.sh ernie/render3d.py
./run.sh 07_ernie_skull_focus.py m2m_ernie        # all 8 runs, about 15 minutes
./run.sh 07_ernie_skull_focus.py m2m_ernie 0:2    # just some runs
```

## Speed and memory (measured on this Mac)

* Every simulation is a 2D 256 x 256 grid; no step needs more than about 1 GB of RAM.
* One k-Wave beam simulation takes about 25 s with the fast engine (about 2.5 minutes with the pure-Python engine).
* To go back to the slow but dependency-free engine, set `BACKEND = "python"` at the top of 02, 04 or 07.
* The fast engine was checked against the Python engine: results agree to about 1 part in a million.
