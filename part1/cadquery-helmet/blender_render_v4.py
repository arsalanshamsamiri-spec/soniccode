"""Photo-quality Cycles renders of SONIC-EEG v4 (run with a Python that has `bpy` 4.2).
usage: python blender_render_v4.py meshes_v4.pkl out_v4/parts_meta.json out_dir [samples] [scale]
"""
import sys, os, json, pickle, math
import numpy as np
import bpy
from mathutils import Vector

PKL, META, OUTD = sys.argv[1:4]
SAMPLES = int(sys.argv[4]) if len(sys.argv) > 4 else 96
SCALE = float(sys.argv[5]) if len(sys.argv) > 5 else 1.0
ONLY = sys.argv[6].split(",") if len(sys.argv) > 6 else None
os.makedirs(OUTD, exist_ok=True)
meta = json.load(open(META)); P = meta["parts"]
ms = pickle.load(open(PKL, "rb"))
assert [m[0] for m in ms] == [p["name"] for p in P]

bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
sc.render.engine = "CYCLES"
sc.cycles.device = "CPU"
sc.cycles.samples = SAMPLES
sc.cycles.use_denoising = True
sc.cycles.max_bounces = 8; sc.cycles.transmission_bounces = 8; sc.cycles.transparent_max_bounces = 16
sc.render.resolution_x = int(1920 * SCALE); sc.render.resolution_y = int(1280 * SCALE)
sc.render.film_transparent = True
sc.view_settings.view_transform = "AgX"
sc.view_settings.look = "AgX - Medium High Contrast"
sc.render.image_settings.file_format = "PNG"; sc.render.image_settings.color_mode = "RGBA"

world = bpy.data.worlds.new("w"); sc.world = world; world.use_nodes = True
bg = world.node_tree.nodes["Background"]; bg.inputs[0].default_value = (0.82, 0.85, 0.9, 1); bg.inputs[1].default_value = 0.35


def material(name, rgba, kind):
    m = bpy.data.materials.new(name); m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    r, g, bl, a = rgba
    b.inputs["Base Color"].default_value = (r ** 2.2, g ** 2.2, bl ** 2.2, 1)
    rough = dict(metal=0.28, plastic=0.38, matte=0.75, skin=0.55, glass=0.06).get(kind, 0.45)
    b.inputs["Roughness"].default_value = rough
    if kind == "metal": b.inputs["Metallic"].default_value = 0.9
    if kind == "plastic": b.inputs["Coat Weight"].default_value = 0.25
    if kind == "skin":
        b.inputs["Subsurface Weight"].default_value = 0.25
        b.inputs["Subsurface Radius"].default_value = (1.0, 0.35, 0.2)
        b.inputs["Subsurface Scale"].default_value = 2.0
    if kind == "glass" or a < 1:
        if a < 0.5:   # water, envelopes: clear glass-like
            b.inputs["Transmission Weight"].default_value = 0.95
            b.inputs["IOR"].default_value = 1.33
            b.inputs["Alpha"].default_value = max(a, 0.25)
        else:
            b.inputs["Alpha"].default_value = a
        m.blend_method = "BLEND"
    return m


objs = []
mats = {}
for (name, v, f), p in zip(ms, P):
    me = bpy.data.meshes.new(name)
    me.from_pydata([tuple(x) for x in np.asarray(v, float) * 0.001], [], [tuple(int(i) for i in t) for t in f])
    me.update()
    ob = bpy.data.objects.new(name, me); sc.collection.objects.link(ob)
    key = (tuple(p["color"]), p.get("kind", "plastic"))
    if key not in mats: mats[key] = material(f"m{len(mats)}", p["color"], p.get("kind", "plastic"))
    me.materials.append(mats[key])
    for poly in me.polygons: poly.use_smooth = True
    mod = ob.modifiers.new("smooth", "NODES") if False else None
    objs.append(ob)
# smooth by angle (auto smooth replacement in 4.1+)
bpy.ops.object.select_all(action="DESELECT")
for ob in objs: ob.select_set(True)
bpy.context.view_layer.objects.active = objs[0]
try:
    bpy.ops.object.shade_smooth_by_angle(angle=math.radians(35))
except Exception as e:
    print("smooth-by-angle unavailable:", e)

cam_data = bpy.data.cameras.new("cam"); cam_data.lens = 70; cam_data.clip_start = 0.01; cam_data.clip_end = 50
cam = bpy.data.objects.new("cam", cam_data); sc.collection.objects.link(cam); sc.camera = cam


def light(name, energy, size, color=(1, 1, 1)):
    l = bpy.data.lights.new(name, "AREA"); l.energy = energy; l.size = size; l.color = color
    o = bpy.data.objects.new(name, l); sc.collection.objects.link(o); return o


L = [light("key", 1, 1.2, (1, 0.97, 0.93)), light("fill", 1, 2.0, (0.9, 0.95, 1)), light("rim", 1, 0.8), light("top", 1, 2.5)]
LE = (60.0, 22.0, 45.0, 18.0)


def aim(o, eye, target):
    o.location = Vector(eye); d = Vector(target) - Vector(eye)
    o.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()


def set_cam(eye, target, lens=70):
    eye = np.asarray(eye, float) * 0.001; target = np.asarray(target, float) * 0.001
    cam_data.lens = lens; aim(cam, eye, target)
    f = target - eye; dist = np.linalg.norm(f); f /= dist
    r = np.cross(f, [0, 0, 1]); r /= np.linalg.norm(r); u = np.cross(r, f)
    rig = [(-0.7 * r + 0.8 * u - 0.5 * f), (0.9 * r + 0.1 * u - 0.6 * f), (0.3 * r + 0.5 * u + 1.0 * f), (0.6 * u)]
    for o, v, e in zip(L, rig, LE):
        v = v / np.linalg.norm(v); aim(o, target + v * dist * 0.9, target)
        o.data.energy = e * (dist * 0.9) ** 2; o.data.size = 0.6 * dist


names = [p["name"] for p in P]; groups = [p["group"] for p in P]


def show(hide=(), only=None, poses=None):
    for i, (ob, n, g) in enumerate(zip(objs, names, groups)):
        vis = (g in only or n in only) if only is not None else not (g in hide or n in hide)
        ob.hide_render = not vis
        ob.location = Vector(poses[i]) * 0.001 if poses is not None else Vector((0, 0, 0))


def render(fn):
    if ONLY and fn not in ONLY: return
    sc.render.filepath = os.path.join(OUTD, fn + ".png")
    bpy.ops.render.render(write_still=True); print("rendered", fn, flush=True)


A = meta["ablate"]; T = np.array(A["tumor"]); ax = np.array(A["axis"])
FL = np.array(meta["v4"]["fusi_L"]["center"]); FR = np.array(meta["v4"]["fusi_R"]["center"])
c = np.array([5.0, -25.0, 20.0])

IGNORE_FIT = {"support_arm", "coupling_hose_inlet", "coupling_hose_outlet"}
VERTS = [np.asarray(v, float)[:: max(1, len(v) // 4000)] for _, v, _ in ms]


def fit(direction, lens=70, margin=1.10, poses=None, up_shift=0.0):
    """aim along `direction` and back off until every visible part fits the frame"""
    pts = np.vstack([VERTS[i] + (poses[i] if poses is not None else 0) for i, ob in enumerate(objs)
                     if not ob.hide_render and names[i] not in IGNORE_FIT])
    lo, hi = np.percentile(pts, 0.2, axis=0), np.percentile(pts, 99.8, axis=0)
    ctr = (lo + hi) / 2
    f = -np.asarray(direction, float); f /= np.linalg.norm(f)
    r = np.cross(f, [0, 0, 1]); r /= np.linalg.norm(r); u = np.cross(r, f)
    q = pts - ctr
    xr, yu, zf = q @ r, q @ u, q @ f
    ctr = ctr + r * (xr.max() + xr.min()) / 2 + u * (yu.max() + yu.min()) / 2
    q = pts - ctr; xr, yu, zf = q @ r, q @ u, q @ f
    hf = math.atan(18.0 / lens); vf = math.atan(18.0 / lens * sc.render.resolution_y / sc.render.resolution_x)
    dist = max(np.abs(xr).max() / math.tan(hf), np.abs(yu).max() / math.tan(vf)) * margin + max(0, -zf.min())
    set_cam(ctr - f * dist, ctr, lens)


show(hide=("target",)); fit((-1.0, 1.15, 0.45)); render("01_hero_front_iso")
show(hide=("target",)); fit((-1.0, -1.0, 0.6)); render("02_assembled_back_iso")
show(hide=("target",)); fit((-1.0, 0.08, 0.06)); render("03_left_side_fusi_ti")
show(hide=("target",)); set_cam(FL + np.array([-600, 220, 170]), FL + np.array([0, -5, 18]), 70); render("04_fusi_probe_closeup")
cut = ("eeg", "imaging", "stim", "nav", "shell", "electronics", "support", "coupling_silicone_skirt", "eeg_textile_cap", "head_scalp", "head_skull",
       "head_csf", "head_brain_cortex_right", "target_beam_envelope", "band_carbon_headband", "band_fusi_articulating_arms")
show(hide=cut); fit((0.85, -0.75, -0.3), margin=1.05); render("05_cutaway_dualband_elements_tumour")
poses = []
for p in P:
    poses.append(np.array(p["dir"]) * p["dist"] * 0.85 if p["group"] not in ("head", "target") else np.zeros(3))
show(poses=poses); fit((-1.0, -1.05, 0.8), poses=poses, margin=1.04); render("06_exploded")
show(hide=("target",)); fit((0.02, -0.04, 1.0)); render("07_top")
only = ("head_brain_cortex_left", "head_brain_cortex_right", "head_cerebellum_stem", "target_tumour_30mm", "target_histotripsy_focus", "fusi_L_rca_aperture_1p2MHz",
        "fusi_R_rca_aperture_1p2MHz", "fusi_L_rca_aperture_2MHz", "fusi_R_rca_aperture_2MHz", "fusi_L_hydrogel_pad", "fusi_R_hydrogel_pad", "ti_carbon_rubber_pads", "ti_saline_sponges", "hybrid_eeg_ti_pads", "fusi_L_rim_hybrid_eeg_ti_pad", "fusi_R_rim_hybrid_eeg_ti_pad", "array_pvdf_2MHz_imaging_film")
show(only=only); fit((-0.9, 1.0, 0.75)); render("08_sensing_layers_on_brain")
