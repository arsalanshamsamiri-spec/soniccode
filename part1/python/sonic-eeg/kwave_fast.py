"""Drop-in replacement for kwave.kspaceFirstOrder.kspaceFirstOrder.

backend="fast" runs k-Wave's compiled C++ engine (kspaceFirstOrder-OMP) through
k-wave-python's classic kspaceFirstOrder2DC API, which (unlike backend="cpp" in
the new API) honours sensor.record=["p_max"] and keeps memory low.
Results are returned in the same layout as backend="python" (C / row order),
so the SONIC-EEG scripts do not need any other change.
Any other backend value is passed straight through to k-wave-python.
Needs the FFTW / HDF5 / OpenMP libraries in tools/kwave-libs (see SETUP.md);
use ./run.sh so the library path is set.
"""
import copy
import numpy as np
from kwave.kspaceFirstOrder import kspaceFirstOrder as _ksfo


def kspaceFirstOrder(kgrid, medium, source, sensor=None, *, pml_size=20, quiet=True, backend="python", **kw):
    if backend != "fast":
        return _ksfo(kgrid, medium, source, sensor, pml_size=pml_size, quiet=quiet, backend=backend, **kw)
    from kwave.kspaceFirstOrder2D import kspaceFirstOrder2DC
    from kwave.options.simulation_options import SimulationOptions
    from kwave.options.simulation_execution_options import SimulationExecutionOptions
    shape = tuple(int(n) for n in kgrid.N)
    mask = np.asarray(sensor.mask, bool)
    import os, uuid
    tag = f"kw_{os.getpid()}_{uuid.uuid4().hex[:8]}"   # unique temp files so several sims can run at once
    so = SimulationOptions(pml_size=pml_size, pml_inside=False, save_to_disk=True, data_cast="single",
                           input_filename=f"{tag}_in.h5", output_filename=f"{tag}_out.h5")
    nth = int(os.environ["OMP_NUM_THREADS"]) if os.environ.get("OMP_NUM_THREADS") else None
    eo = SimulationExecutionOptions(is_gpu_simulation=False, show_sim_log=not quiet, num_threads=nth)
    # the classic API grows kgrid etc. in place when the PML is outside, so work on copies
    kgrid, source, sensor, medium = (copy.deepcopy(o) for o in (kgrid, source, sensor, medium))
    try:
        out = kspaceFirstOrder2DC(kgrid, source, sensor, medium, so, eo)
    finally:
        for fn in (so.input_filename, so.output_filename):
            try: os.remove(fn)
            except OSError: pass
    res = {}
    # classic k-Wave orders sensor points column-major (MATLAB); convert to row-major like backend="python"
    f_idx = np.flatnonzero(mask.ravel(order="F"))          # sensor points in F order (flat F index)
    rows, cols = np.unravel_index(f_idx, shape, order="F")
    c_order = np.argsort(np.ravel_multi_index((rows, cols), shape, order="C"))
    for key in sensor.record:
        if key not in out:
            continue
        v = np.asarray(out[key])
        if key == "p_max" or key == "p_min" or key == "p_rms" or key == "p_final":
            res[key] = v.ravel()[c_order]
        else:  # time series: return (n_points, Nt) in row-major point order
            if v.shape[0] != len(f_idx):
                v = v.T
            res[key] = v[c_order]
    return res
