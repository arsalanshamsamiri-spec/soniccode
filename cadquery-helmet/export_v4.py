"""Build the SONIC-EEG v4 model and write every deliverable into ./out_v4"""
import os, json, csv, shutil, pickle, numpy as np, cadquery as cq, trimesh
import sonic_eeg_v4 as m


def tess(shape, tol=0.02, ang=0.12):
    v, t = shape.tessellate(tol, ang)
    return trimesh.Trimesh(np.array([(p.x, p.y, p.z) for p in v], float), np.array(t, int), process=False)
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakePolygon, BRepBuilderAPI_MakeFace, BRepBuilderAPI_Sewing, BRepBuilderAPI_MakeSolid
from OCP.gp import gp_Pnt
from OCP.TopoDS import TopoDS
from OCP.TopAbs import TopAbs_SHELL
from OCP.TopExp import TopExp_Explorer
OUT = m.OUT
meta = m.main()
P = m.PARTS
for d in ("step_parts", "stl_printable", "stl_mesh_parts"): shutil.rmtree(os.path.join(OUT, d), ignore_errors=True)

def mesh_to_shape(tm, max_faces=9000):
    """faceted B-rep solid from a closed triangle mesh (for STEP / Onshape)"""
    if len(tm.faces) > max_faces:
        tm = tm.simplify_quadric_decimation(face_count=max_faces)
    sew = BRepBuilderAPI_Sewing(1e-3)
    V = tm.vertices
    for f in tm.faces:
        a, b, c = (gp_Pnt(*map(float, V[i])) for i in f)
        poly = BRepBuilderAPI_MakePolygon(a, b, c, True)
        if not poly.IsDone(): continue
        face = BRepBuilderAPI_MakeFace(poly.Wire(), True)
        if face.IsDone(): sew.Add(face.Face())
    sew.Perform()
    sh = sew.SewedShape()
    try:
        exp = TopExp_Explorer(sh, TopAbs_SHELL); shells = []
        while exp.More(): shells.append(TopoDS.Shell_s(exp.Current())); exp.Next()
        ms = BRepBuilderAPI_MakeSolid()
        for s_ in shells: ms.Add(s_)
        return cq.Shape.cast(ms.Solid())
    except Exception:
        return cq.Shape.cast(sh)

os.makedirs(os.path.join(OUT, "stl_mesh_parts"), exist_ok=True)
for p in P:
    if isinstance(p["shape"], trimesh.Trimesh):
        p["shape"].export(os.path.join(OUT, "stl_mesh_parts", p["name"] + ".stl"))
        p["mesh"] = p["shape"]
        budget = dict(head_scalp=5000, head_skull=3000, head_csf=4000, head_brain_cortex_left=6000,
                      head_brain_cortex_right=6000, head_cerebellum_stem=2500, eeg_textile_cap=5000,
                      coupling_degassed_water=6000, coupling_silicone_skirt=2500, target_tumour_30mm=2500, target_treatment_margin_5mm=1500, target_histotripsy_focus=300, target_beam_envelope=400, band_carbon_headband=3000).get(p["name"], 3000)
        p["shape"] = mesh_to_shape(p["shape"], budget)
        print("faceted", p["name"])
for p in P:
    d = os.path.join(OUT, "step_parts", p["group"]); os.makedirs(d, exist_ok=True)
    cq.exporters.export(p["shape"], os.path.join(d, p["name"] + ".step"))
def assembly(offset=False, groups=None):
    top = cq.Assembly(name="SONIC_EEG_v4"); subs = {}
    for p in P:
        g = p["group"]
        if groups and g not in groups: continue
        if g not in subs: subs[g] = cq.Assembly(name=g)
        sh = p["shape"]
        if offset and g not in ("head", "target"):
            sh = sh.translate(cq.Vector(*(np.array(p["dir"]) * p["dist"] * 0.75)))
        subs[g].add(sh, name=p["name"], color=cq.Color(*p["color"]))
    for g, a in subs.items(): top.add(a, name=g)
    return top
assembly().save(os.path.join(OUT, "SONIC-EEG-v4_full_assembly.step"))
assembly(offset=True).save(os.path.join(OUT, "SONIC-EEG-v4_exploded_layout.step"))
assembly(groups=("eeg", "therapy_array", "shell", "coupling", "electronics", "support", "imaging", "stim", "nav")).save(os.path.join(OUT, "SONIC-EEG-v4_device_only.step"))
assembly(groups=("head", "target")).save(os.path.join(OUT, "SONIC-EEG-v4_head_tumour_target.step"))
PRINT = ["fusi_L_probe_housing", "fusi_R_probe_housing", "ti_electrode_housings", "pod_ti_stimulator_4ch", "pod_ti_stimulator_lid", "rx_mux_module_1_384to128", "nav_reference_star", "shell_rim_flange", "support_hub", "pod_eeg_amp_and_blanking", "pod_lid", "hv_connector_module_1_128ch", "eeg_Cz_holder", "eeg_Cz_active_housing"]
os.makedirs(os.path.join(OUT, "stl_printable"), exist_ok=True)
for p in P:
    if p["name"] in PRINT:
        cq.exporters.export(p["shape"], os.path.join(OUT, "stl_printable", p["name"] + ".stl"), tolerance=0.01, angularTolerance=0.1)
steps = sorted(set(p["step"] for p in P))
with open(os.path.join(OUT, "disassembly_sequence.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["order", "step_id", "label", "part", "dir_x", "dir_y", "dir_z", "distance_mm"])
    order = 0
    for s in steps:
        if not any(p["step"] == s and p["dist"] > 0 for p in P): continue
        order += 1
        for p in P:
            if p["step"] == s:
                w.writerow([order, s, meta["steps"].get(s, meta["steps"].get(str(s), "")), p["name"], *[round(x, 4) for x in p["dir"]], p["dist"]])
with open(os.path.join(OUT, "electrode_positions_10-05.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(meta["electrodes"][0].keys())); w.writeheader(); w.writerows(meta["electrodes"])
json.dump(meta, open(os.path.join(OUT, "parts_meta.json"), "w"), indent=1)
def tm(p): return p["mesh"] if "mesh" in p else tess(p["shape"], 0.03, 0.15)
pickle.dump([(p["name"], *(lambda t: (np.asarray(t.vertices), np.asarray(t.faces)))(tm(p))) for p in P], open("meshes_v4.pkl", "wb"))
print("done", len(P), "parts")
