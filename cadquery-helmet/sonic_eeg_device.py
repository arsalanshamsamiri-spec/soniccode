"""
SONIC-EEG headset: parametric CadQuery model
============================================

A wearable research headset that combines
  * a 64-channel EEG cap (10-10 layout, active Ag/AgCl electrodes),
  * a 256-element (16 x 16) 500 kHz 2D phased ultrasound array on a
    two-axis gimbal, aimed through the skull at visual cortex (V1),
  * a carbon-tube helmet frame with a ratchet headband, and
  * a vertex-mounted electronics pod (EEG front end, FPGA, battery, fan),
worn on a layered placeholder head (scalp / skull / CSF / brain) in the
spirit of the SimNIBS "ernie" layer renders used in the project.

Coordinate system (all units mm):
  origin = centre of the head ellipsoid
  +X = subject's right, +Y = nose (front), +Z = up

Run:   python sonic_eeg_device.py            -> builds everything into ./out
Every dimension lives in the PARAMETERS block. Change one, re-run.
"""
import json, math, os, sys, time
import numpy as np
import cadquery as cq
import trimesh
import manifold3d as mf
from scipy.interpolate import RegularGridInterpolator
from scipy import ndimage

# ============================================================
# PARAMETERS
# ============================================================
# --- Anatomical head (built by head_v2.py from fsaverage / MNI152 templates) ---
HEAD_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "head_v2.npz")
V1_TARGET = (-7.0, -86.0, 4.0)  # mm, left calcarine cortex (primary visual cortex); snapped to the cortex

# --- EEG electrodes (active Ag/AgCl, actiCAP-style) ---
CAP_T = 1.0           # mm textile cap thickness
GEL_D, GEL_H = 9.0, 2.0          # mm electrolyte gel plug
PELLET_D, PELLET_H = 8.0, 1.5    # mm sintered Ag/AgCl pellet
HOLDER_OD, HOLDER_ID, HOLDER_H = 14.0, 9.4, 7.0  # mm cap grommet
HOLDER_FLANGE_D, HOLDER_FLANGE_T = 20.0, 1.2
BODY_D, BODY_H = 12.0, 9.0       # mm active electrode housing
GEL_PORT_D = 3.0                 # mm syringe port through housing
CABLE_D, CABLE_L = 2.6, 22.0     # mm cable stub

# --- Ultrasound transducer (2D phased array) ---
F0_KHZ = 500.0                  # design frequency
N_EL = 16                       # elements per side -> 256 total
PITCH = 3.0                     # mm  (= lambda in water at 500 kHz)
KERF = 0.4                      # mm
PZT_T = 4.0                     # mm  (half-wave thickness of PZT at 500 kHz)
MATCH_T = 1.5                   # mm  quarter-wave matching layer
BACKING_T = 16.0                # mm  tungsten-epoxy backing
HOUSING_OD, HOUSING_WALL = 76.0, 3.0
HOUSING_LEN = 40.0              # mm sleeve length (front lip to rear face)
PAD_T = 10.0                    # mm hydrogel coupling pad at centre
TX_SITE = ("Pz", "POz", 0.80)   # array centred this far from Pz toward POz (keeps Oz/O1/O2)
# beam axis is solved so the focus lands on V1_TARGET; gimbal tilt/roll are reported
FOCUS_W, FOCUS_L = 5.0, 15.0    # mm focal spot (FWHM) width / length, from sims
GIMBAL_R_IN, GIMBAL_R_OUT, GIMBAL_H = 41.0, 48.0, 10.0
FRAME_RING_R_IN, FRAME_RING_R_OUT, FRAME_RING_H = 52.0, 62.0, 10.0
PIVOT_H = 30.0                  # mm gimbal centre above the scalp (auto-raised for clearance)
PIN_D = 6.0

# --- Helmet frame ---
FRAME_OFFSET = 24.0   # mm frame tube centreline above scalp (clears electrodes)
TUBE_OD, TUBE_ID = 10.0, 7.0    # mm carbon tube
NODE_D = 18.0         # mm printed joint lugs

# --- Electronics pod ---
POD_W, POD_D, POD_H = 96.0, 76.0, 30.0
POD_WALL = 2.4
POD_CORNER_R = 8.0

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")

# ============================================================
# HELPERS
# ============================================================
V = cq.Vector
def nrm(v):
    v = np.asarray(v, float); return v / np.linalg.norm(v)

def box(x0, x1, y0, y1, z0, z1):
    return cq.Solid.makeBox(x1 - x0, y1 - y0, z1 - z0, V(x0, y0, z0))

def cyl(r, h, base=(0, 0, 0), d=(0, 0, 1)):
    return cq.Solid.makeCylinder(r, h, V(*base), V(*d))

def rbox(w, d, h, r, z0=0.0):
    """rounded-corner box centred in XY, bottom at z0"""
    return (cq.Workplane("XY").workplane(offset=z0).rect(w, d).extrude(h)
            .edges("|Z").fillet(r).val())

def frame_loc(origin, z, y_hint):
    z = nrm(z); y = np.asarray(y_hint, float); y = nrm(y - np.dot(y, z) * z)
    x = np.cross(y, z)
    return cq.Location(cq.Plane(origin=tuple(map(float, origin)), xDir=tuple(map(float, x)),
                                normal=tuple(map(float, z))))

def sph(theta, phi):
    t, p = math.radians(theta), math.radians(phi)
    return np.array([math.sin(t) * math.cos(p), math.sin(t) * math.sin(p), math.cos(t)])

class Head:
    """anatomical head: meshes + signed distance field to the scalp (+ outside)"""
    def __init__(self, path=HEAD_FILE):
        d = np.load(path)
        self.d = d
        sdf, lo = d["sdf"], d["lo"]
        ax = [lo[i] + np.arange(sdf.shape[i]) for i in range(3)]
        self.f = RegularGridInterpolator(ax, sdf, bounds_error=False, fill_value=None)
        g = np.gradient(ndimage.gaussian_filter(sdf, 2.5))
        self.g = [RegularGridInterpolator(ax, gi, bounds_error=False, fill_value=0.0) for gi in g]
        fid = d["fid"]; self.lpa, self.nas, self.rpa = fid
        self.c0 = (self.lpa + self.rpa) / 2          # 10-20 sphere centre (between the ears)
        self.scalp = trimesh.Trimesh(d["scalp_outer_v"], d["scalp_outer_f"], process=False)
    def mesh(self, k):
        return trimesh.Trimesh(self.d[k + "_v"], self.d[k + "_f"], process=False)
    def sdf(self, p): return float(self.f(np.atleast_2d(p))[0])
    def normal(self, p):
        p = np.atleast_2d(p); return nrm([g(p)[0] for g in self.g])
    def ray(self, u, level=0.0, origin=None):
        o = self.c0 if origin is None else np.asarray(origin, float); u = nrm(u)
        lo_t, hi_t = 0.0, 260.0
        for _ in range(60):
            m = (lo_t + hi_t) / 2
            if self.sdf(o + m * u) < level: lo_t = m
            else: hi_t = m
        return o + lo_t * u
HEAD = None
def HM():
    global HEAD
    if HEAD is None: HEAD = Head()
    return HEAD
def scalp_point(theta, phi):
    p = HM().ray(sph(theta, phi)); return p, HM().normal(p)
def dir_point(u, offset=0.0):
    p = HM().ray(u, offset); return p, HM().normal(p)
def surf_point(theta, phi, offset):
    return HM().ray(sph(theta, phi), offset)

def tm_from_shape(shape, tol=0.05, ang=0.2):
    v, t = shape.tessellate(tol, ang)
    return trimesh.Trimesh(np.array([(p.x, p.y, p.z) for p in v]), np.array(t), process=True)
def to_mf(m): return mf.Manifold(mf.Mesh(vert_properties=np.asarray(m.vertices, np.float32), tri_verts=np.asarray(m.faces, np.uint32)))
def from_mf(M):
    me = M.to_mesh(); r = trimesh.Trimesh(me.vert_properties[:, :3], me.tri_verts, process=True); return r

def _sweep(pts, od, id_, periodic):
    P = [V(*map(float, p)) for p in pts]
    path = cq.Wire.assembleEdges([cq.Edge.makeSpline(P, periodic=periodic)])
    t0 = path.tangentAt(0)
    outer = cq.Wire.makeCircle(od / 2, P[0], t0)
    inner = [cq.Wire.makeCircle(id_ / 2, P[0], t0)] if id_ else []
    sol = cq.Solid.sweep(outer, inner, path, makeSolid=True, isFrenet=True)
    if not sol.isValid() or sol.Volume() <= 0: raise ValueError("bad sweep")
    return sol

def tube(points, od, id_=None, periodic=False, min_gap=4.0):
    pts = [np.asarray(points[0], float)]
    for p in points[1:]:
        p = np.asarray(p, float)
        if np.linalg.norm(p - pts[-1]) >= min_gap: pts.append(p)
    if not periodic and np.linalg.norm(np.asarray(points[-1], float) - pts[-1]) > 1e-6:
        pts[-1] = np.asarray(points[-1], float)
    for attempt in range(4):
        try:
            return _sweep(pts, od, id_, periodic)
        except Exception:
            if len(pts) <= 3: break
            # light Laplacian smoothing of the interior points, then retry
            q = [pts[0]] + [(pts[i - 1] + 2 * pts[i] + pts[i + 1]) / 4 for i in range(1, len(pts) - 1)] + [pts[-1]]
            pts = q if attempt % 2 == 0 else [pts[0]] + pts[1:-1][::2] + [pts[-1]]
    raise ValueError("sweep failed")

def slerp(a, b, t):
    a, b = nrm(a), nrm(b); om = math.acos(np.clip(a @ b, -1, 1))
    if om < 1e-9: return a
    return (math.sin((1 - t) * om) * a + math.sin(t * om) * b) / math.sin(om)

# ============================================================
# PART REGISTRY
# ============================================================
PARTS = []   # each: name, shape, color rgba, group, step (disassembly order), explode dir, dist
def add(name, shape, color, group, step, direction=(0, 0, 1), dist=120.0, kind="plastic"):
    """shape: CadQuery shape (exact B-rep) or trimesh.Trimesh (anatomy, cap, pad)"""
    PARTS.append(dict(name=name, shape=shape, color=tuple(color), group=group, kind=kind,
                      step=step, dir=list(map(float, nrm(direction))), dist=float(dist)))

C = dict(  # palette
    scalp=(0.93, 0.70, 0.60, 1), skull=(0.95, 0.90, 0.76, 1), csf=(0.45, 0.65, 0.95, 1),
    gray=(0.86, 0.72, 0.70, 1), cereb=(0.78, 0.62, 0.60, 1), sulc=(0.50, 0.50, 0.52, 1), v1=(0.90, 0.20, 0.20, 1),
    focus=(1.0, 0.45, 0.05, 1), cap=(0.12, 0.14, 0.18, 1), holder=(0.85, 0.86, 0.88, 1),
    pellet=(0.70, 0.72, 0.74, 1), gel=(0.55, 0.80, 0.95, 1), ebody=(0.10, 0.45, 0.85, 1),
    eref=(0.95, 0.95, 0.95, 1), egnd=(0.15, 0.15, 0.15, 1), cable=(0.08, 0.08, 0.09, 1),
    pzt=(0.78, 0.66, 0.38, 1), match=(0.92, 0.88, 0.75, 1), backing=(0.25, 0.25, 0.28, 1),
    flex=(0.85, 0.55, 0.10, 1), pcb=(0.05, 0.40, 0.18, 1), chip=(0.10, 0.10, 0.11, 1),
    alu=(0.72, 0.74, 0.78, 1), anod=(0.20, 0.22, 0.26, 1), steel=(0.80, 0.81, 0.83, 1),
    hydro=(0.62, 0.86, 0.92, 1), carbon=(0.16, 0.16, 0.17, 1), nylon=(0.93, 0.93, 0.90, 1),
    accent=(0.95, 0.40, 0.10, 1), foam=(0.30, 0.32, 0.35, 1), batt=(0.20, 0.30, 0.60, 1),
    copper=(0.80, 0.50, 0.25, 1), led=(0.10, 0.95, 0.30, 1),
)

# Disassembly steps (order parts come off). Head layers are last, ernie style.
STEP_NAMES = {}
TXINFO = {}
def step(i, label):
    STEP_NAMES[i] = label; return i

# ============================================================
# 1. ANATOMICAL HEAD (fsaverage scalp + cortex, smooth skull/CSF layers)
# ============================================================
def build_head():
    H = HM()
    add("head_brain_cortex_left", H.mesh("pial_l"), C["gray"], "head", step(40, "Brain: V1 target + focal spot"), (0, 0, 1), 0, "matte")
    add("head_brain_cortex_right", H.mesh("pial_r"), C["gray"], "head", 40, (0, 0, 1), 0, "matte")
    add("head_cerebellum_stem", H.mesh("cereb"), C["cereb"], "head", 40, (0, 0, 1), 0, "matte")
    add("head_csf", H.mesh("csf"), C["csf"], "head", step(39, "Peel CSF"), (0, 0, 1), 280, "glass")
    add("head_skull", H.mesh("skull"), C["skull"], "head", step(38, "Peel skull"), (0, 0, 1), 280, "matte")
    add("head_scalp", H.mesh("scalp"), C["scalp"], "head", step(37, "Peel scalp"), (0, 0, 1), 280, "skin")

# ============================================================
# 2. EEG CAP + 64 ELECTRODES
# ============================================================
EEG64 = ("Fp1 Fp2 AF7 AF3 AFz AF4 AF8 F7 F5 F3 F1 Fz F2 F4 F6 F8 FT9 FT7 FC5 FC3 FC1 FCz FC2 FC4 FC6 FT8 FT10 "
         "T7 C5 C3 C1 Cz C2 C4 C6 T8 TP9 TP7 CP5 CP3 CP1 CPz CP2 CP4 CP6 TP8 TP10 P7 P5 P3 P1 Pz P2 P4 P6 P8 "
         "PO7 PO3 POz PO4 PO8 O1 Oz O2").split()
_EEG = None
def eeg_positions():
    """unit directions from the 10-20 centre to each standard 10-05 position (MNE standard_1005,
    in fsaverage space, i.e. the same space as this head)"""
    global _EEG
    if _EEG is None:
        import mne
        mont = mne.channels.make_standard_montage("standard_1005")
        d = mont.get_positions(); assert d["coord_frame"] == "mri"   # already in fsaverage MRI space
        pos = d["ch_pos"]
        _EEG = {}
        for n in EEG64:
            p = np.asarray(pos[n])
            _EEG[n] = nrm(p * 1000.0 - HM().c0)
    return _EEG

def electrode_parts():
    """local frame: +Z outward normal, z=0 on scalp"""
    z_cap = CAP_T
    gel = cq.Solid.makeCone(GEL_D / 2, PELLET_D / 2 - 0.3, GEL_H, V(0, 0, 0.0))
    pellet = cyl(PELLET_D / 2, PELLET_H, (0, 0, GEL_H))
    holder = (cq.Workplane("XY").circle(HOLDER_OD / 2).circle(HOLDER_ID / 2).extrude(HOLDER_H)
              .faces("<Z").workplane(offset=-(z_cap + HOLDER_FLANGE_T), invert=True)
              .circle(HOLDER_FLANGE_D / 2).circle(HOLDER_ID / 2).extrude(HOLDER_FLANGE_T).val())
    holder = holder.fuse(cyl(HOLDER_FLANGE_D / 2 - 1, 0.8, (0, 0, -0.0)).cut(cyl(HOLDER_ID / 2, 1, (0, 0, -0.1))))
    # four grip ribs on the grommet
    for k in range(4):
        rib = box(-0.8, 0.8, HOLDER_OD / 2 - 0.4, HOLDER_OD / 2 + 1.2, z_cap + HOLDER_FLANGE_T, HOLDER_H)
        holder = holder.fuse(rib.rotate(V(0, 0, 0), V(0, 0, 1), 45 + 90 * k))
    z0 = GEL_H + PELLET_H
    body = (cq.Workplane("XY").workplane(offset=z0).circle(BODY_D / 2).extrude(BODY_H)
            .faces(">Z").edges().fillet(2.5).val())
    body = body.fuse(cyl(HOLDER_OD / 2 + 1.2, 1.6, (0, 0, HOLDER_H)))        # seating collar
    body = body.fuse(cyl(2.6, 6.5, (0, 0, z0 + BODY_H - 3.5), (0, 1, 0)))     # cable strain boss (toward vertex)
    body = body.fuse(cyl(1.8, 1.2, (0, 6.3, z0 + BODY_H - 3.5), (0, 1, 0)))     # boss lip
    body = body.cut(cyl(GEL_PORT_D / 2, 30, (0, 0, -1)))                        # gel syringe port
    led = cyl(1.0, 1.0, (3.2, -1.5, z0 + BODY_H - 0.6))
    cable = cyl(CABLE_D / 2, CABLE_L, (5.5, 0, z0 + BODY_H - 3.5), (1, 0, 0.18))
    return dict(gel=gel, pellet=pellet, holder=holder, body=body, led=led, cable=cable)

def clip_mesh(m, gv):
    """keep the part of a triangle mesh where the per-vertex field gv < 0, cutting
    triangles exactly along the gv = 0 iso-line (gives a smooth cap edge)"""
    Vv = list(m.vertices); F = m.faces; inside = gv < 0
    cnt = inside[F].sum(1)
    out = [F[cnt == 3]]
    cache = {}
    def cut(i, j):
        k = (min(i, j), max(i, j))
        if k not in cache:
            t = gv[i] / (gv[i] - gv[j]); Vv.append(m.vertices[i] + t * (m.vertices[j] - m.vertices[i])); cache[k] = len(Vv) - 1
        return cache[k]
    extra = []
    for f in F[(cnt > 0) & (cnt < 3)]:
        poly = []
        for a_, b_ in ((f[0], f[1]), (f[1], f[2]), (f[2], f[0])):
            if inside[a_]: poly.append(a_)
            if inside[a_] != inside[b_]: poly.append(cut(a_, b_))
        for k in range(1, len(poly) - 1): extra.append([poly[0], poly[k], poly[k + 1]])
    if extra: out.append(np.array(extra))
    r = trimesh.Trimesh(np.array(Vv), np.vstack(out), process=True)
    return r

def cap_mesh(tx, holes_pts):
    """textile cap: the scalp skin patch above the cap line, offset into a 1 mm shell,
    with grommet holes and the transducer window cut by mesh booleans"""
    H = HM(); sc = H.scalp
    cen = sc.vertices
    u = cen - H.c0; u /= np.linalg.norm(u, axis=1)[:, None]
    theta = np.degrees(np.arccos(np.clip(u[:, 2], -1, 1)))
    phi = np.degrees(np.arctan2(u[:, 1], u[:, 0])) % 360
    s_ = np.sin(np.radians(phi)); c_ = np.cos(np.radians(phi))
    tmax = 96.0 - 6.0 * np.clip(s_, 0, 1) ** 2 + 8.0 * np.clip(-s_, 0, 1) ** 2   # forehead high, nape low
    g = theta - tmax
    for e in (H.lpa, H.rpa):                                                       # ear openings (smooth max)
        ge = (26.0 - np.linalg.norm(cen - (e + np.array([0, 0, 8.0])), axis=1)) * 0.9
        g = 0.5 * (g + ge + np.sqrt((g - ge) ** 2 + 4.0))
    patch = clip_mesh(sc, g)
    # keep the largest connected piece
    parts = patch.split(only_watertight=False); patch = max(parts, key=lambda m: m.area)
    vn = patch.vertex_normals
    inner = patch.vertices + vn * 0.4; outer = patch.vertices + vn * (0.4 + CAP_T)
    n = len(patch.vertices); F = patch.faces
    faces = [F[:, ::-1], F + n]
    be = trimesh.grouping.group_rows(np.sort(patch.edges, axis=1), require_count=1)
    edges = patch.edges[be]
    for a_, b_ in edges:
        faces.append(np.array([[a_, b_, b_ + n], [a_, b_ + n, a_ + n]]))
    shell = trimesh.Trimesh(np.vstack([inner, outer]), np.vstack(faces), process=True)
    shell.fix_normals()
    cutters = []
    for p, nn in holes_pts:
        c = trimesh.creation.cylinder(radius=HOLDER_ID / 2 + 0.4, height=30, sections=40)
        c.apply_transform(trimesh.geometry.align_vectors([0, 0, 1], nn)); c.apply_translation(p)
        cutters.append(c)
    w = trimesh.creation.cylinder(radius=HOUSING_OD / 2 + 5, height=60, sections=96)
    w.apply_transform(trimesh.geometry.align_vectors([0, 0, 1], tx["n_s"])); w.apply_translation(tx["p_s"])
    cutters.append(w)
    try:
        M = to_mf(shell)
        for c in cutters: M = M - to_mf(c)
        out = from_mf(M)
        if len(out.faces) > 1000: return out
    except Exception as e:
        print("cap boolean failed:", e)
    return shell

def route_cable(p0, u_el, end, tx, lift=17.0, idx=0):
    """cable from an electrode boss, along the offset surface, to the pod's harness boot;
    cables from behind the transducer detour around it"""
    H = HM()
    pts = [p0, p0 + H.normal(p0) * 7]
    cz = nrm(end - H.c0)
    u_tx = nrm(tx["p_s"] - H.c0)
    def blocked(u):
        return math.degrees(math.acos(np.clip(nrm(u) @ u_tx, -1, 1))) < 30
    way = [nrm(u_el)]
    if any(blocked(slerp(u_el, cz, k / 10)) for k in range(1, 10)):
        side = 1 if (u_el[0] > 0 or (abs(u_el[0]) < 1e-3 and idx % 2)) else -1
        way.append(sph(68, 270 + side * 52))
        way.append(sph(40, 270 + side * 70))
    way.append(cz)
    for a_, b_ in zip(way[:-1], way[1:]):
        om = math.degrees(math.acos(np.clip(a_ @ b_, -1, 1)))
        nseg = max(2, int(om / 10))
        for k in range(1, nseg + (0 if b_ is cz else 1)):
            pts.append(H.ray(slerp(a_, b_, k / nseg), lift))
    jitter = np.array([0, ((idx % 7) - 3) * 2.0, ((idx // 7) % 5 - 2) * 2.0])
    pts.append(end + jitter + np.array([-6, 0, 0])); pts.append(end + jitter)
    return pts

def build_eeg(tx, pod_conn):
    pos = eeg_positions(); H = HM()
    kept, dropped = {}, []
    ax_in = -tx["axis"]
    for n, u in pos.items():
        p, nn = dir_point(u)
        # distance from the transducer/pad cylinder (axis through the face centre)
        rel = p - tx["face"]; along = rel @ ax_in
        radial = np.linalg.norm(rel - along * ax_in)
        if radial < HOUSING_OD / 2 + 9 and -60 < along < 30: dropped.append(n)
        else: kept[n] = (u, p, nn)
    ep = electrode_parts()
    holes, info = [], []
    for n, (u, p, nn) in kept.items():
        # local y points toward the vertex so the cable boss faces up-and-over
        up = nrm(np.array([0, 0, 1.0]) - nn * nn[2]) if abs(nn[2]) < 0.97 else np.array([0, 1.0, 0])
        loc = frame_loc(p, nn, up)
        col = C["eref"] if n == "FCz" else (C["egnd"] if n == "AFz" else C["ebody"])
        tag = f"eeg_{n}"
        add(f"{tag}_active_housing", ep["body"].moved(loc), col, "eeg", step(31, "Lift out active electrodes"), nn, 90)
        add(f"{tag}_status_led", ep["led"].moved(loc), C["led"], "eeg", 31, nn, 90)
        add(f"{tag}_agcl_pellet", ep["pellet"].moved(loc), C["pellet"], "eeg", 31, nn, 90, "metal")
        add(f"{tag}_gel", ep["gel"].moved(loc), C["gel"], "eeg", step(32, "Wipe electrolyte gel"), nn, 60, "glass")
        add(f"{tag}_holder", ep["holder"].moved(loc), C["holder"], "eeg", step(33, "Pop out cap grommets"), nn, 45)
        boss = np.array(cq.Vertex.makeVertex(0, 6.5, GEL_H + PELLET_H + BODY_H - 3.5).moved(loc).toTuple())
        try:
            cab = tube(route_cable(boss, u, pod_conn, tx, idx=len(info)), CABLE_D)
            add(f"{tag}_cable", cab, C["cable"], "eeg", step(30, "Unplug electrode cables"), (0, 0, 1), 140)
        except Exception as e:
            print("cable failed", n, e)
        holes.append((p, nn))
        info.append(dict(name=n, x=round(p[0], 2), y=round(p[1], 2), z=round(p[2], 2),
                         nx=round(nn[0], 4), ny=round(nn[1], 4), nz=round(nn[2], 4),
                         role="reference" if n == "FCz" else ("ground" if n == "AFz" else "active")))
    cap = cap_mesh(tx, holes)
    add("eeg_textile_cap", cap, C["cap"], "eeg", step(34, "Pull off EEG cap"), (0, 0.15, 1), 220, "matte")
    # ear-clip references A1/A2 on the ear lobes
    for e, sx, nm in ((H.lpa, -1, "A1"), (H.rpa, 1, "A2")):
        lobe = e + np.array([0, -4.0, -14.0])
        q = H.ray(np.array([sx, 0, 0.0]), 0.0, origin=lobe - np.array([sx * 40.0, 0, 0])) + np.array([sx * 6.0, 0, 0])
        clip = (box(-2, 2, -6, 6, -7, 7).translate(V(-6, 0, 0)).fuse(box(-2, 2, -6, 6, -7, 7).translate(V(6, 0, 0)))
                .fuse(cyl(3, 16, (-8, 0, 7), (1, 0, 0))).fuse(cyl(1.6, 22, (0, 0, 7), (0, 0, 1))))
        add(f"eeg_earclip_{nm}", clip.translate(V(*(q + np.array([sx * 0.5, 0, 0])))), C["ebody"], "eeg", 30, (sx, 0, -0.3), 70)
    return info, dropped

# ============================================================
# 3. ULTRASOUND TRANSDUCER + GIMBAL
# ============================================================
def _vec(loc, v):
    return np.array(cq.Vertex.makeVertex(*v).moved(loc).toTuple())

def build_transducer():
    H = HM(); pos = eeg_positions()
    na, nb, t = TX_SITE
    u_site = nrm(slerp(pos[na], pos[nb], t))
    p_s, n_s = dir_point(u_site)
    ydir = nrm(np.array([0, 0, 1.0]) - n_s * n_s[2])           # toward vertex along the meridian
    site = frame_loc(p_s, n_s, ydir)
    pl = H.mesh("pial_l"); pl_n = trimesh.Trimesh(pl.vertices, pl.faces, process=True)
    k = np.argmin(np.linalg.norm(pl_n.vertices - np.array(V1_TARGET), axis=1))
    T = pl_n.vertices[k] - pl_n.vertex_normals[k] * 1.5         # 1.5 mm into the grey matter
    face_h_rel = None
    pivot_h = PIVOT_H
    R = HOUSING_OD / 2
    for _ in range(12):                                          # raise the pivot until the face clears
        G = _vec(site, (0, 0, pivot_h))
        d_in = nrm(T - G)
        o = _vec(site, (0, 0, 0))
        dl = np.array([(_vec(site, e) - o) @ d_in for e in ((1, 0, 0), (0, 1, 0), (0, 0, 1))])
        w = -dl                                                  # housing +z (outward) in site coords
        alpha = math.degrees(math.asin(np.clip(-w[1], -1, 1)))
        beta = math.degrees(math.atan2(w[0], w[2]))
        face_h = pivot_h - PAD_T - 6.0
        hloc = site * cq.Location(V(0, 0, pivot_h)) * cq.Location(V(0, 0, 0), V(0, 1, 0), beta) \
            * cq.Location(V(0, 0, 0), V(1, 0, 0), alpha) * cq.Location(V(0, 0, -face_h))
        rim = [_vec(hloc, (R * math.cos(a), R * math.sin(a), 0)) for a in np.linspace(0, 2 * math.pi, 24, endpoint=False)]
        if min(H.sdf(q) for q in rim) > 4.0: break
        pivot_h += 3.0
    axis_out = nrm(_vec(hloc, (0, 0, 1)) - _vec(hloc, (0, 0, 0)))
    assert axis_out @ (-d_in) > 0.999, "gimbal solve failed"
    face_c = _vec(hloc, (0, 0, 0))
    focus_depth = float(np.linalg.norm(T - face_c))
    print(f"transducer: tilt {alpha:.1f} deg, roll {beta:.1f} deg, pivot {pivot_h:.0f} mm, face-to-focus {focus_depth:.1f} mm")
    gl_outer = site * cq.Location(V(0, 0, pivot_h))
    gl = gl_outer * cq.Location(V(0, 0, 0), V(0, 1, 0), beta)   # inner gimbal ring frame (rolled)
    TXINFO.update(tilt=alpha, roll=beta, pivot=pivot_h, depth=focus_depth)

    # --- sleeve housing (anodised aluminium), open at back, lip at front ---
    sleeve = cyl(R, HOUSING_LEN, (0, 0, -1.0)).cut(cyl(R - HOUSING_WALL, HOUSING_LEN + 2, (0, 0, 0.6)))
    sleeve = sleeve.cut(cyl(R - HOUSING_WALL - 2.5, 5, (0, 0, -2)))             # front window (lip 2.5)
    for sx in (-1, 1):                                                           # pivot bosses
        sleeve = sleeve.fuse(cyl(6, 4.5, (sx * (R - 0.5), 0, face_h), (sx, 0, 0)))
        sleeve = sleeve.cut(cyl(PIN_D / 2 + 0.15, 10, (sx * (R - 2), 0, face_h), (sx, 0, 0)))
    for k in range(4):                                                            # rear screw bosses
        a = math.radians(45 + 90 * k)
        bx, by = (R - 4.2) * math.cos(a), (R - 4.2) * math.sin(a)
        sleeve = sleeve.fuse(cyl(3.6, 8, (bx, by, HOUSING_LEN - 9))).cut(cyl(1.25, 10, (bx, by, HOUSING_LEN - 9.5)))
    for k in range(24):                                                           # knurled grip flutes
        a = 360 * k / 24
        flute = cyl(1.0, 14, (R + 0.35, 0, HOUSING_LEN - 18)).rotate(V(0, 0, 0), V(0, 0, 1), a)
        sleeve = sleeve.cut(flute)
    sleeve = sleeve.cut(box(-6, 6, R - 4, R + 1, 8, 14))                          # alignment notch
    add("tx_housing_sleeve", sleeve.moved(hloc), C["anod"], "transducer", step(19, "Slide off housing sleeve"), axis_out, 160)

    # --- acoustic stack ---
    match = cyl(R - HOUSING_WALL - 0.2, MATCH_T, (0, 0, 0.6))
    add("tx_matching_layer", match.moved(hloc), C["match"], "transducer", step(17, "Matching layer"), axis_out, 70)
    z_pzt = 0.6 + MATCH_T
    w = PITCH - KERF
    els = []
    for i in range(N_EL):
        for j in range(N_EL):
            x = (i - (N_EL - 1) / 2) * PITCH; y = (j - (N_EL - 1) / 2) * PITCH
            els.append(box(x - w / 2, x + w / 2, y - w / 2, y + w / 2, z_pzt, z_pzt + PZT_T))
    pzt = cq.Compound.makeCompound(els)
    add("tx_piezo_array_16x16", pzt.moved(hloc), C["pzt"], "transducer", step(16, "256-element PZT array"), axis_out, 95)
    z_flex = z_pzt + PZT_T
    side = N_EL * PITCH + 4
    flex = box(-side / 2, side / 2, -side / 2, side / 2, z_flex, z_flex + 0.3)
    for k in range(4):                                                            # folded flex tails
        tail = box(-18, 18, side / 2 - 0.3, side / 2, z_flex, z_flex + BACKING_T + 6)
        flex = flex.fuse(tail.rotate(V(0, 0, 0), V(0, 0, 1), 90 * k))
    add("tx_flex_interconnect", flex.moved(hloc), C["flex"], "transducer", step(15, "Flex interconnect"), axis_out, 120)
    z_back = z_flex + 0.3
    backing = rbox(side - 4, side - 4, BACKING_T, 3, z_back)
    add("tx_backing_block", backing.moved(hloc), C["backing"], "transducer", step(14, "Tungsten-epoxy backing"), axis_out, 145)
    # rear interposer PCB with mux chips + connectors
    z_pcb = z_back + BACKING_T + 1.0
    pcb = cyl(R - HOUSING_WALL - 0.6, 1.6, (0, 0, z_pcb))
    for k in range(4):
        a = math.radians(45 + 90 * k)
        pcb = pcb.cut(cyl(3.9, 3, ((R - 4.2) * math.cos(a), (R - 4.2) * math.sin(a), z_pcb - 0.5)))
    add("tx_interposer_pcb", pcb.moved(hloc), C["pcb"], "transducer", step(13, "Interposer PCB + mux ICs"), axis_out, 165)
    chips = []
    for (cx, cy) in [(-12, -12), (12, -12), (-12, 12), (12, 12)]:
        chips.append(box(cx - 6, cx + 6, cy - 6, cy + 6, z_pcb + 1.6, z_pcb + 2.8))
    chips.append(box(-15, 15, -2.5, 2.5, z_pcb + 1.6, z_pcb + 6.0))              # board-to-board connector
    add("tx_mux_ics_and_connector", cq.Compound.makeCompound(chips).moved(hloc), C["chip"], "transducer", 13, axis_out, 165)
    # rear cap with cable gland + heat fins + 4 screws
    z_cap = HOUSING_LEN - 1.0
    cap = cyl(R, 4.0, (0, 0, z_cap))
    for k in range(-4, 5):
        if abs(k) <= 1: continue
        cap = cap.fuse(box(-R * 0.8 * math.cos(math.asin(min(0.99, abs(k) * 7 / R))), R * 0.8 * math.cos(math.asin(min(0.99, abs(k) * 7 / R))),
                           k * 7 - 1, k * 7 + 1, z_cap + 4, z_cap + 9))
    gland_body = cyl(8, 10, (0, 0, z_cap + 4)).fuse(
        cq.Workplane("XY").workplane(offset=z_cap + 6).polygon(6, 20).extrude(4).val())
    cap = cap.fuse(gland_body).cut(cyl(5.2, 30, (0, 0, z_cap - 1)))
    for k in range(4):
        a = math.radians(45 + 90 * k)
        cap = cap.cut(cyl(1.4, 10, ((R - 4.2) * math.cos(a), (R - 4.2) * math.sin(a), z_cap - 1)))
        cap = cap.cut(cyl(2.6, 2, ((R - 4.2) * math.cos(a), (R - 4.2) * math.sin(a), z_cap + 2.5)))
    add("tx_rear_cap_heatsink", cap.moved(hloc), C["alu"], "transducer", step(12, "Rear cap + cable gland"), axis_out, 120)
    screws = []
    for k in range(4):
        a = math.radians(45 + 90 * k)
        sx, sy = (R - 4.2) * math.cos(a), (R - 4.2) * math.sin(a)
        head = cyl(2.4, 2.0, (sx, sy, z_cap + 2.5)).cut(
            cq.Workplane("XY").workplane(offset=z_cap + 3.5).center(sx, sy).polygon(6, 2.3).extrude(2).val())
        screws.append(head.fuse(cyl(1.25, 9, (sx, sy, z_cap - 6.5))))
    add("tx_rear_cap_screws_M2.5", cq.Compound.makeCompound(screws).moved(hloc), C["steel"], "transducer",
        step(11, "Rear cap screws"), axis_out, 90)
    # hydrogel coupling pad: cylinder under the face, minus the real scalp (conforms to the head)
    padc = tm_from_shape(cyl(R - 2, 60, (0, 0, -60 + 0.6)).moved(hloc), 0.05, 0.1)
    try:
        pad = from_mf(to_mf(padc) - to_mf(H.scalp))
        pad = max(pad.split(only_watertight=False), key=lambda m: m.volume)
    except Exception as e:
        print("pad boolean failed", e); pad = padc
    add("tx_hydrogel_coupling_pad", pad, C["hydro"], "transducer", step(36, "Peel hydrogel coupling pad"), n_s, 140, "glass")

    # --- gimbal: inner ring pivots on x pins (tilt), frame ring on y pins (roll) ---
    gring = cyl(GIMBAL_R_OUT, GIMBAL_H, (0, 0, -GIMBAL_H / 2)).cut(cyl(GIMBAL_R_IN, GIMBAL_H + 2, (0, 0, -GIMBAL_H / 2 - 1)))
    for sx in (-1, 1):
        gring = gring.cut(cyl(PIN_D / 2 + 0.15, 20, (sx * (GIMBAL_R_IN - 2), 0, 0), (sx, 0, 0)))
    for sy in (-1, 1):
        gring = gring.fuse(cyl(4.5, FRAME_RING_R_IN - GIMBAL_R_OUT + 0.5, (0, sy * (GIMBAL_R_OUT - 0.5), 0), (0, sy, 0)))
        gring = gring.cut(cyl(PIN_D / 2 + 0.15, 30, (0, sy * (GIMBAL_R_IN - 1), 0), (0, sy, 0)))
    # tilt scale tick marks
    for k in range(-6, 7):
        t = box(-0.4, 0.4, -1.2, 0, GIMBAL_H / 2 - 0.1, GIMBAL_H / 2 + 0.6).translate(V(0, GIMBAL_R_OUT, 0))
        gring = gring.fuse(t.rotate(V(0, 0, 0), V(0, 0, 1), 90 + 5 * k))
    add("gimbal_inner_ring", gring.moved(gl), C["accent"], "gimbal", step(20, "Gimbal inner ring"), axis_out, 210)
    pins = []
    for sx in (-1, 1):
        pin = cyl(PIN_D / 2, GIMBAL_R_OUT - R + 4, (sx * (R - 1.5), 0, 0), (sx, 0, 0))
        pin = pin.fuse(cyl(5, 2, (sx * (GIMBAL_R_OUT + 0.2), 0, 0), (sx, 0, 0)))
        pins.append(pin)
    add("gimbal_tilt_pins", cq.Compound.makeCompound(pins).moved(gl), C["steel"], "gimbal", step(18, "Tilt pivot pins"), (0, 0, 1), 0)
    # tilt pins are radial: explode them sideways in local x (handled in exporter via per-part dir)
    PARTS[-1]["dir"] = list(map(float, nrm(np.array(cq.Vertex.makeVertex(1, 0, 0).moved(gl).toTuple()) -
                                            np.array(cq.Vertex.makeVertex(0, 0, 0).moved(gl).toTuple()))))
    PARTS[-1]["dist"] = 60.0
    # outer frame ring (fixed to helmet), roll pins, locking thumb knobs
    fring = cyl(FRAME_RING_R_OUT, FRAME_RING_H, (0, 0, -FRAME_RING_H / 2)).cut(
        cyl(FRAME_RING_R_IN, FRAME_RING_H + 2, (0, 0, -FRAME_RING_H / 2 - 1)))
    for sy in (-1, 1):
        fring = fring.cut(cyl(PIN_D / 2 + 0.15, 20, (0, sy * (FRAME_RING_R_IN - 2), 0), (0, sy, 0)))
    lugs = {}
    for nm, ang in (("top", 90), ("left", 180), ("right", 0), ("bottom", 270)):
        a = math.radians(ang)
        c0 = (math.cos(a) * (FRAME_RING_R_OUT + 4), math.sin(a) * (FRAME_RING_R_OUT + 4), 0)
        lug = cyl(NODE_D / 2, FRAME_RING_H, (c0[0], c0[1], -FRAME_RING_H / 2))
        fring = fring.fuse(lug.cut(cyl(TUBE_OD / 2, 30, (c0[0], c0[1], -15)).rotate(V(*c0), V(-math.sin(a), math.cos(a), 0), 0)))
        lugs[nm] = np.array(cq.Vertex.makeVertex(*c0).moved(gl_outer).toTuple())
    add("frame_transducer_ring", fring.moved(gl_outer), C["nylon"], "frame", step(26, "Transducer ring mount"), (0, -0.3, 1), 160)
    knobs = []
    for sy in (-1, 1):
        k = cyl(PIN_D / 2, 14, (0, sy * (GIMBAL_R_OUT - 4), 0), (0, sy, 0))
        knob = cyl(7, 6, (0, sy * (FRAME_RING_R_OUT + 0.0), 0), (0, sy, 0))
        for f in range(12):
            knob = knob.cut(cyl(1.0, 6, (7.2, sy * FRAME_RING_R_OUT, 0), (0, sy, 0)).rotate(V(0, 0, 0), V(0, 1, 0), 30 * f))
        knobs.append(k.fuse(knob))
    add("gimbal_roll_pins_thumb_knobs", cq.Compound.makeCompound(knobs).moved(gl_outer), C["accent"], "gimbal",
        step(21, "Roll pins + thumb knobs"), (0, 0, 1), 0)
    PARTS[-1]["dir"] = list(map(float, nrm(_vec(gl_outer, (0, 1, 0)) - _vec(gl_outer, (0, 0, 0)))))
    PARTS[-1]["dist"] = 70.0

    # focal spot (ellipsoid along the beam) + V1 dipole marker at the target
    fz = frame_loc(T, axis_out, np.cross(axis_out, [1, 0, 0]))
    spot = cq.Solid.makeSphere(1.0, angleDegrees1=-90, angleDegrees2=90)
    spot = trimesh.creation.icosphere(4, 1.0); spot.apply_scale([FOCUS_W / 2, FOCUS_W / 2, FOCUS_L / 2])
    M = np.eye(4); M[:3, 2] = axis_out; M[:3, 0] = nrm(np.cross([0, 0, 1.0], axis_out) if abs(axis_out[2]) < 0.99 else [1, 0, 0])
    M[:3, 1] = np.cross(M[:3, 2], M[:3, 0]); M[:3, 3] = T; spot.apply_transform(M)
    add("target_ultrasound_focal_spot", spot, C["focus"], "target", 40, (0, 0, 1), 0, "plastic")
    beam = trimesh.creation.cone(radius=R - 6, height=focus_depth, sections=64)   # converging beam (from face to focus)
    B = np.eye(4); B[:3, 2] = -axis_out; B[:3, 0] = M[:3, 0]; B[:3, 1] = np.cross(B[:3, 2], B[:3, 0]); B[:3, 3] = face_c
    beam.apply_transform(B)
    beam.update_faces(np.abs(beam.face_normals @ axis_out) < 0.98)   # open cone (no base disc)
    beam.remove_unreferenced_vertices()
    add("target_beam_cone", beam, (1.0, 0.48, 0.08, 0.55), "target", 40, (0, 0, 1), 0, "glass")
    nn_t = H.normal(T)
    dip = cyl(1.0, 10, (0, 0, -5)).fuse(cq.Solid.makeCone(2.4, 0, 5, V(0, 0, 5)))
    add("target_V1_dipole_marker", dip.moved(frame_loc(T, nn_t, (0, 0, 1) if abs(nn_t[2]) < 0.9 else (0, 1, 0))), C["v1"], "target", 40, (0, 0, 1), 0)

    gland_out = np.array(cq.Vertex.makeVertex(0, 0, HOUSING_LEN + 14).moved(hloc).toTuple())
    return dict(site=site, gl=gl, lugs=lugs, gland_out=gland_out, axis=axis_out, face=face_c,
                focus=T, p_s=p_s, n_s=n_s)

# ============================================================
# 4. HELMET FRAME
# ============================================================
def hb_theta(phi):
    s, cphi = math.sin(math.radians(phi)), math.cos(math.radians(phi))
    return 82.0 - 4.0 * cphi**2 + 14.0 * max(0.0, -s) ** 2

def build_frame(tx):
    H = FRAME_OFFSET
    hb_pts = [surf_point(hb_theta(phi), phi, H) for phi in np.arange(0, 360, 12)]
    hb = cq.Compound.makeCompound([tube(hb_pts[:16], TUBE_OD, TUBE_ID),          # front half (phi 0..180)
                                   tube(hb_pts[15:] + [hb_pts[0]], TUBE_OD, TUBE_ID)])  # back half
    add("frame_headband_tube", hb, C["carbon"], "frame",
        step(28, "Headband"), (0, 0, 1), 230)
    # coronal arch ear-to-ear over Cz
    cor = [surf_point(t, 0, H) for t in np.linspace(hb_theta(0), 0, 7)][:-1] + \
          [surf_point(0, 0, H)] + [surf_point(t, 180, H) for t in np.linspace(0, hb_theta(180), 7)][1:]
    add("frame_coronal_arch", tube(cor, TUBE_OD, TUBE_ID), C["carbon"], "frame", step(27, "Arches"), (0, 0, 1), 300)
    # sagittal arch: forehead -> vertex -> transducer ring top lug
    sag_f = [surf_point(t, 90, H) for t in np.linspace(hb_theta(90), 0, 7)]
    end = tx["lugs"]["top"]
    sag_b = [surf_point(t, 270, H) for t in (10.0,)]
    sag = sag_f + sag_b + [end]
    add("frame_sagittal_arch", tube(sag, TUBE_OD, TUBE_ID), C["carbon"], "frame", 27, (0, 0.3, 1), 300)
    # struts ring -> headband
    struts = []
    for nm, phi in (("left", 222), ("right", 318), ("bottom", 270)):
        a = tx["lugs"][nm]
        b = surf_point(hb_theta(phi), phi, H)
        mid = (a + b) / 2; mn = nrm(mid - HM().c0); mid = mid + mn * 4
        struts.append(tube([a, mid, b], TUBE_OD, TUBE_ID))
    add("frame_ring_struts", cq.Compound.makeCompound(struts), C["carbon"], "frame", 27, (0, -1, 0.4), 200)
    # joint lugs (printed nylon nodes)
    nodes = []
    node_pts = [surf_point(hb_theta(p), p, H) for p in (0, 90, 180, 222, 270, 318)] + [surf_point(0, 0, H)]
    for p in node_pts:
        nodes.append(cq.Solid.makeSphere(NODE_D / 2, V(*p), angleDegrees1=-90, angleDegrees2=90))
    add("frame_joint_nodes", cq.Compound.makeCompound(nodes), C["nylon"], "frame", step(29, "Joint nodes, posts, foam pads"), (0, 0, 1), 260)
    # foam standoff feet: post from frame to cap
    feet = []
    pads = []
    el = [nrm(v) for k, v in eeg_positions().items()]
    for ph0 in (90, 0, 180, 270):
        best = None
        for dth in np.arange(-4, 13, 1.0):
            for dph in np.arange(-16, 17, 2.0):
                th, ph = hb_theta(ph0) + dth, ph0 + dph
                u = sph(th, ph)
                clr = min(math.degrees(math.acos(np.clip(u @ e, -1, 1))) for e in el)
                score = clr - 0.15 * abs(dth) - 0.05 * abs(dph)
                if best is None or score > best[0]: best = (score, th, ph)
        _, th, ph = best
        p, n = scalp_point(th, ph)
        base = p + n * (CAP_T + 1.5 + 6)
        dense = [surf_point(hb_theta(f), f, H) for f in np.arange(0, 360, 1.0)]
        q = min(dense, key=lambda d: np.linalg.norm(d - base))
        feet.append(tube([base, base + n * 4, (base + n * 4 + q) / 2, q], 7.0))
        pads.append(cyl(11, 6, tuple(p + n * (CAP_T + 1.5)), tuple(n)))
    add("frame_standoff_posts", cq.Compound.makeCompound(feet), C["nylon"], "frame", 29, (0, 0, 1), 260)
    add("frame_foam_pads", cq.Compound.makeCompound(pads), C["foam"], "frame", 29, (0, 0, 1), 150)
    # ratchet dial at the back of the headband
    p = surf_point(hb_theta(270), 270, H); n = nrm(p - HM().c0)
    rl = frame_loc(p + n * 6, n, (0, 0, 1))
    housing = cyl(22, 10, (0, 0, -5)).fuse(box(-30, 30, -7, 7, -5, 3))
    dial = cyl(18, 8, (0, 0, 5))
    for k in range(30):
        dial = dial.cut(cyl(1.2, 8, (18.3, 0, 5)).rotate(V(0, 0, 0), V(0, 0, 1), 12 * k))
    dial = dial.fuse(cq.Workplane("XY").workplane(offset=13).text("SONIC", 4.5, 0.8, combine=False).val())
    add("frame_ratchet_housing", housing.moved(rl), C["nylon"], "frame", step(25, "Ratchet housing"), n, 120)
    add("frame_ratchet_dial", dial.moved(rl), C["accent"], "frame", step(24, "Ratchet knob"), n, 120)
    return dict(vertex=surf_point(0, 0, H))

# ============================================================
# 5. ELECTRONICS POD (vertex)
# ============================================================
def build_pod(fr, tx):
    vz = fr["vertex"][2]
    z0 = vz + TUBE_OD / 2 + 4.0          # pod floor
    W, D, H, wall, r = POD_W, POD_D, POD_H, POD_WALL, POD_CORNER_R
    # saddle clamp on the tube crossing
    saddle = rbox(46, 46, z0 - (vz - 7), 6, vz - 7)
    saddle = saddle.cut(tube([(-40, 0, vz), (0, 0, vz + 0.001), (40, 0, vz)], TUBE_OD + 0.4))
    saddle = saddle.cut(tube([(0, -40, vz), (0.001, 0, vz), (0, 40, vz)], TUBE_OD + 0.4))
    add("pod_vertex_saddle_clamp", saddle, C["nylon"], "pod", step(10, "Vertex saddle clamp"), (0, 0, 1), 140)
    # base tray
    tray = rbox(W, D, H * 0.6, r, z0).cut(rbox(W - 2 * wall, D - 2 * wall, H, r - wall, z0 + wall))
    for x in np.linspace(-30, 30, 9):                                    # side vents
        tray = tray.cut(box(x - 1.4, x + 1.4, -D, D, z0 + 6, z0 + H * 0.6 - 4))
    tray = tray.fuse(*[box(x - 1.6, x + 1.6, -D / 2 + 0.5, D / 2 - 0.5, z0 + wall, z0 + 5) for x in (-20, 20)]) if False else tray
    bosses = []
    for sx in (-1, 1):
        for sy in (-1, 1):
            bx, by = sx * (W / 2 - 7), sy * (D / 2 - 7)
            tray = tray.fuse(cyl(3.5, H * 0.6 - wall, (bx, by, z0 + wall))).cut(cyl(1.3, H, (bx, by, z0 + wall + 1)))
            px, py = sx * (W / 2 - 14), sy * (D / 2 - 12)
            tray = tray.fuse(cyl(2.8, 5, (px, py, z0 + wall))).cut(cyl(1.1, 8, (px, py, z0 + wall + 1)))
    tray = tray.cut(box(-W / 2 - 1, -W / 2 + wall + 1, -6, 6, z0 + 7, z0 + 13))         # harness connector cut
    tray = tray.cut(box(W / 2 - wall - 1, W / 2 + 1, -9, 9, z0 + 6, z0 + 14))           # coax + USB-C cut
    add("pod_base_tray", tray, C["anod"], "pod", step(9, "Pod base tray"), (0, 0, 1), 200)
    # main PCB + parts
    zp = z0 + wall + 5
    pcb = rbox(W - 2 * wall - 3, D - 2 * wall - 3, 1.6, 4, zp)
    for sx in (-1, 1):
        for sy in (-1, 1):
            pcb = pcb.cut(cyl(1.6, 4, (sx * (W / 2 - 14), sy * (D / 2 - 12), zp - 1)))
            pcb = pcb.cut(cyl(4.0, 4, (sx * (W / 2 - 7), sy * (D / 2 - 7), zp - 1)))
    add("pod_main_pcb", pcb, C["pcb"], "pod", step(7, "Main PCB (EEG AFE + FPGA)"), (0, 0, 1), 150)
    zt = zp + 1.6
    comps = []
    comps.append(box(-11.5, 11.5, -11.5, 11.5, zt, zt + 2.4))                   # FPGA BGA
    for i in range(8):                                                          # 8x ADS1299-class AFEs (64 ch)
        x = -38 + (i % 4) * 11; y = 22 if i < 4 else -22
        comps.append(box(x - 5, x + 5, y - 5, y + 5, zt, zt + 1.2))
    for x, y in [(30, 18), (30, 8), (30, -2)]:                                   # regulators
        comps.append(box(x - 3.5, x + 3.5, y - 3, y + 3, zt, zt + 2.0))
    comps.append(box(18, 24, -22, -18, zt, zt + 1.0))                            # crystal
    comps.append(box(-W / 2 + 3, -W / 2 + 13, -5, 5, zt, zt + 6))                # 68-pin harness connector
    comps.append(box(W / 2 - 13, W / 2 - 4, -8, -1, zt, zt + 5))                 # MCX coax bank
    comps.append(box(W / 2 - 11, W / 2 - 3, 2, 7, zt, zt + 3.2))                 # USB-C
    comps.append(box(10, 26, 8, 14, zt, zt + 1.4))                               # flash
    add("pod_pcb_components", cq.Compound.makeCompound(comps), C["chip"], "pod", 7, (0, 0, 1), 150)
    leds = cq.Compound.makeCompound([cyl(1.0, 1.2, (24 + 4 * k, -30, zt)) for k in range(3)])
    add("pod_status_leds", leds, C["led"], "pod", 7, (0, 0, 1), 150)
    hs = box(-12, 12, -12, 12, zt + 2.4, zt + 4.4)
    for k in range(7):
        hs = hs.fuse(box(-12, 12, -11 + k * 3.6, -9.8 + k * 3.6, zt + 4.4, zt + 13))
    add("pod_fpga_heatsink", hs, C["alu"], "pod", step(6, "FPGA heatsink"), (0, 0, 1), 130)
    # battery pack (2S Li-ion) under PCB? -> beside heatsink on PCB standoffs
    batt = rbox(34, 56, 11, 3, zt + 2.0).translate(V(-26, 0, 0))
    add("pod_battery_2S_liion", batt, C["batt"], "pod", step(5, "Battery pack"), (0, 0, 1), 170)
    strap = box(-44, -8, -3, 3, zt + 13, zt + 14.2)
    add("pod_battery_strap", strap, C["foam"], "pod", step(4, "Battery strap"), (0, 0, 1), 140)
    # fan
    zf = zt + 13.5
    fan_frame = box(10, 40, -15, 15, zf, zf + 8).cut(cyl(13.5, 10, (25, 0, zf - 1)))
    for sx in (11.8, 38.2):
        for sy in (-13.2, 13.2):
            fan_frame = fan_frame.cut(cyl(1.6, 10, (sx, sy, zf - 1)))
    rotor = cyl(5, 7, (25, 0, zf + 0.5))
    for k in range(7):
        blade = box(4, 13, -1.6, 1.6, zf + 1.5, zf + 6.5).rotate(V(4, 0, zf + 4), V(5, 0, zf + 4), 25)
        rotor = rotor.fuse(blade.translate(V(25, 0, 0)).rotate(V(25, 0, 0), V(25, 0, 1), k * 360 / 7))
    add("pod_fan_frame", fan_frame, C["chip"], "pod", step(3, "Cooling fan"), (0, 0, 1), 160)
    add("pod_fan_rotor", rotor, C["foam"], "pod", 3, (0, 0, 1), 180)
    # lid with vent grille + embossed label + light pipe + button
    zl = z0 + H * 0.6
    lid = rbox(W, D, H * 0.4, r, zl).cut(rbox(W - 2 * wall, D - 2 * wall, H * 0.4 - wall, r - wall, zl - 0.01))
    lid = lid.faces(">Z").edges().fillet(3) if False else lid
    for k in range(9):
        lid = lid.cut(cq.Workplane("XY").workplane(offset=zl + H * 0.4 - wall - 1)
                      .center(25, -12 + k * 3).slot2D(22, 1.6).extrude(wall + 2).val())
    lid = lid.fuse(cq.Workplane("XY").workplane(offset=zl + H * 0.4).center(-18, 6)
                   .text("SONIC-EEG", 8, 0.8, combine=False, halign="center").val())
    lid = lid.fuse(cq.Workplane("XY").workplane(offset=zl + H * 0.4).center(-18, -6)
                   .text("256 el  |  500 kHz  |  64 ch", 3.6, 0.6, combine=False, halign="center").val())
    for sx in (-1, 1):
        for sy in (-1, 1):
            bx, by = sx * (W / 2 - 7), sy * (D / 2 - 7)
            lid = lid.fuse(cyl(3.5, H * 0.4 - wall, (bx, by, zl))).cut(cyl(1.6, H, (bx, by, zl - 1)))
            lid = lid.cut(cyl(3.0, 2, (bx, by, zl + H * 0.4 - 1.5)))
    lid = lid.cut(cyl(1.6, 10, (28, -30, zl)))       # light pipe hole
    lid = lid.cut(cyl(4.2, 10, (-38, -28, zl)))      # power button hole
    add("pod_lid", lid, C["anod"], "pod", step(2, "Pod lid"), (0, 0, 1), 220)
    extras = cq.Compound.makeCompound([cyl(1.5, H * 0.4 + 0.5, (28, -30, zl - 2)),
                                       cyl(4.0, 3, (-38, -28, zl + H * 0.4 - 2.4))])
    add("pod_light_pipe_and_button", extras, C["accent"], "pod", 2, (0, 0, 1), 250)
    screws = []
    for sx in (-1, 1):
        for sy in (-1, 1):
            bx, by = sx * (W / 2 - 7), sy * (D / 2 - 7)
            s = cyl(2.7, 1.8, (bx, by, zl + H * 0.4 - 1.5)).cut(
                cq.Workplane("XY").workplane(offset=zl + H * 0.4 - 0.5).center(bx, by).polygon(6, 2.2).extrude(1).val())
            screws.append(s.fuse(cyl(1.25, 16, (bx, by, zl + H * 0.4 - 17.5))))
    add("pod_lid_screws_M2.5x16", cq.Compound.makeCompound(screws), C["steel"], "pod", step(1, "Lid screws"), (0, 0, 1), 120)
    # cables: transducer coax trunk + EEG harness trunk
    pod_side = np.array([W / 2 + 6, 0, zp + 6])
    g = tx["gland_out"]; ax = tx["axis"]
    Hh = HM(); u_g = nrm(g - Hh.c0); u_p = nrm(pod_side - Hh.c0)
    lvl = Hh.sdf(g + ax * 14)
    pts = [g - ax * 10, g + ax * 4, g + ax * 14]
    for k, L in ((0.25, max(lvl, 78)), (0.5, 76), (0.75, 62)):
        pts.append(Hh.ray(slerp(u_g, u_p, k), L))
    pts += [pod_side + np.array([16, -22, 4]), pod_side + np.array([9, -4, 0]), pod_side]
    trunk = tube(pts, 10.0, min_gap=6.0)
    add("cable_transducer_coax_trunk", trunk, C["cable"], "pod", step(8, "Unplug cable trunks"), (0.4, -0.5, 1), 160)
    # EEG harness breakout boot on the pod's left side: every electrode cable ends on its face
    boot = cyl(9, 20, (-W / 2 - 20, 0, zt + 3), (1, 0, 0)).fuse(cyl(11, 4, (-W / 2 - 4, 0, zt + 3), (1, 0, 0)))
    for k in range(6):
        boot = boot.cut(cyl(9.6, 1.0, (-W / 2 - 18 + 2.6 * k, 0, zt + 3), (1, 0, 0)).cut(cyl(8.6, 1.0, (-W / 2 - 18 + 2.6 * k, 0, zt + 3), (1, 0, 0))))
    add("cable_eeg_harness_boot", boot, C["cable"], "pod", 8, (-1, 0, 0.3), 120, "matte")
    return dict(conn=np.array([-W / 2 - 20.5, 0, zt + 3]))

# ============================================================
# BUILD + EXPORT
# ============================================================
def _get(n): return next(p for p in PARTS if p["name"] == n)
def cleanup():
    """Clear intentional overlaps so every part is a clean, separable body."""
    tubes = [_get(n)["shape"] for n in ("frame_headband_tube", "frame_coronal_arch", "frame_sagittal_arch", "frame_ring_struts")]
    bores = cq.Compound.makeCompound([t for t in tubes])
    def cut(name, *tools):
        p = _get(name); r = p["shape"].cut(*tools)
        sols = [x for x in r.Solids() if x.Volume() > 5.0]
        p["shape"] = sols[0] if len(sols) == 1 else cq.Compound.makeCompound(sols)
    cut("frame_joint_nodes", bores)
    cut("pod_vertex_saddle_clamp", bores, _get("frame_joint_nodes")["shape"])
    cut("frame_ratchet_housing", bores, _get("frame_joint_nodes")["shape"])
    cut("frame_standoff_posts", bores)
    cut("frame_ring_struts", _get("frame_transducer_ring")["shape"])
    cut("frame_sagittal_arch", _get("frame_transducer_ring")["shape"])

def main():
    t0 = time.time()
    os.makedirs(OUT, exist_ok=True)
    print("head ..."); build_head()
    print("transducer ..."); tx = build_transducer()
    print("frame ..."); fr = build_frame(tx)
    print("pod ..."); pod = build_pod(fr, tx)
    print("eeg ...")
    p_s, n_s = tx["p_s"], tx["n_s"]
    info, dropped = build_eeg(tx, pod["conn"])
    cleanup()
    print(f"built {len(PARTS)} parts in {time.time()-t0:.0f}s; electrodes dropped under array: {dropped}")
    meta = dict(parts=[{k: v for k, v in p.items() if k != "shape"} for p in PARTS],
                steps=STEP_NAMES, electrodes=info, dropped_under_array=dropped,
                transducer=dict(site=list(map(float, p_s)), normal=list(map(float, n_s)),
                                axis=list(map(float, tx["axis"])), face_center=list(map(float, tx["face"])),
                                focus=list(map(float, tx["focus"])), **{k: float(v) for k, v in TXINFO.items()}))
    return meta

if __name__ == "__main__":
    meta = main()
    import pickle
    with open(os.path.join(OUT, "parts.pkl"), "wb") as f:
        pickle.dump([(p["name"], p["shape"]) for p in PARTS], f)
    with open(os.path.join(OUT, "parts_meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
