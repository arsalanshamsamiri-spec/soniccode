"""Print-ready STLs of the v4 housings, each in its own frame with the print-bed face at Z=0.
Uses the same parameters as sonic_eeg_v4.py. PETG, 0.2 mm layers, 3 walls, 20% gyroid."""
import os, cadquery as cq, trimesh, numpy as np
import sonic_eeg_v4 as m
from sonic_eeg_device import cyl, rbox, V
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out_v4", "stl_print_ready")
os.makedirs(OUT, exist_ok=True)
W, D, Hh = m.FUSI_HOUSING
# fUSI probe shell: aperture side down on the bed (z=0), hollow for the RCA stack, cable bore at the top
body = (cq.Workplane("XY").rect(W, D).workplane(offset=Hh - 3).rect(W - 8, D - 8).loft().val())
body = body.fuse(cq.Workplane("XY").workplane(offset=Hh - 3).rect(W - 8, D - 8).extrude(4).edges(">Z").fillet(1.5).val())
for k in range(3):
    body = body.fuse(cq.Workplane("XY").workplane(offset=5 + 5 * k).rect(W + 1.2, D + 1.2).extrude(1.2).edges("|Z").fillet(6).val())
cavity = cq.Workplane("XY").workplane(offset=-0.1).rect(m.FUSI_AP + 2, m.FUSI_AP + 2).workplane(offset=Hh - 8).rect(W - 16, D - 16).loft().val()
body = body.cut(cavity).cut(cyl(4.2, 20, (0, 0, Hh - 6)))
probe = body.fuse(cq.Solid.makeSphere(9.0, V(0, D / 2 + 12, Hh * 0.55))).fuse(cyl(5.0, 16, (0, D / 2 - 2, Hh * 0.55), (0, 1, 0)))
sp, pd, bd, sn = m.ti_electrode()
ti = bd.translate(V(0, 0, -(m.TI_SPONGE_T + m.TI_PAD_T)))                      # recess side down
ti = ti.mirror("XY").translate(V(0, 0, m.TI_HOUSING_H))                          # flat top on the bed
pod = rbox(84, 56, 22, 8, 0).cut(rbox(78, 50, 30, 6, 2.5))
lid = rbox(84, 56, 2.5, 8, 0)
mux = rbox(56, 36, 14, 4, 0).cut(rbox(52, 32, 14, 3, 2)).fuse(rbox(24, 10, 6, 2, 14).cut(rbox(20, 6, 8, 1, 13)))
parts = dict(fusi_probe_shell=probe, ti_electrode_housing_x16=ti, ti_stimulator_pod=pod, ti_stimulator_lid=lid, rx_mux_enclosure=mux)
for n, s in parts.items():
    bb = s.BoundingBox(); s = s.translate(V(0, 0, -bb.zmin))
    f = os.path.join(OUT, n + ".stl"); cq.exporters.export(s, f, tolerance=0.01, angularTolerance=0.1)
    t = trimesh.load(f)
    if not t.is_watertight:   # drop stray sliver triangles from the tessellator
        t = max(t.split(only_watertight=False), key=lambda x: len(x.faces)); t.export(f)
    print(n, "watertight", t.is_watertight, "size", (t.bounds[1] - t.bounds[0]).round(1))
