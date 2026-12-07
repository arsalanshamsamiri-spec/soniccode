import sys, time
import gen_data as G
from common import DATA
ids = []
for k in range(400):
    ids += [f"p{1160 + k}", f"p{200 + k}"]
w, n = int(sys.argv[1]), int(sys.argv[2])
for k, i in enumerate(ids):
    if k % n != w: continue
    f = DATA / f"{i}.npz"
    if f.exists(): continue
    t0 = time.time(); d = G.make(i); G.np.savez_compressed(f, **d); print(i, f"{time.time()-t0:.0f}s", flush=True)
