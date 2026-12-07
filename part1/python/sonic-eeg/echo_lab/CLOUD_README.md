# Cloud job: extra training skulls for the skull-echo push (Day 15)

Unzip, keep the layout (kwave_fast.py and 07_ernie_skull_focus.py next to the echo_lab/ folder).
Needs: numpy scipy matplotlib nibabel k-wave-python (0.6.x).
If the compiled k-Wave binary works in your environment (kwave_fast.py, backend "fast") use it; otherwise
`export KWAVE_BACKEND=python` (slower, same physics: Day 13 numbers reproduced identically with both).

Generate ONLY these ids (the Mac already makes p0..p199, p1000..p1159 and the ernie slices):
    cd echo_lab
    python extra_ids.py <worker> <n_workers>      # p200..p599 (Day 14 random) and p1160..p1559 (thick), interleaved
Each output is data/<id>.npz (~1 MB). Every ~25 files, zip them (zip -j batch_XX.zip data/*.npz for the new ones)
and put the zips in /mnt/project-files/science-fair/echo_lab_data/. Do NOT generate anything for the ernie test slices.
Each skull = 3 k-Wave sims (two pings + one time-reversal). Check one file: keys g, truth, echo_pw1200, echo_bb0, oracle.

Check first: `python -c "import gen_data as G, numpy as np; d=G.make('p1'); r=np.load('../reference/p1_mac.npz'); print(np.abs(d['echo_bb0']-r['echo_bb0']).max()/np.abs(r['echo_bb0']).max(), np.angle(np.exp(1j*(d['oracle']-r['oracle']))).std())"`
Both numbers should be small (< 0.02 and < 0.05 rad). If not, report it rather than generating.
