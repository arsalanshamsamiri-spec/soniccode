"""
SONIC-EEG Ablate: parametric CadQuery model of the tumour-killing helmet (v3)
=============================================================================

The v2 headset had one 48 mm, 256-element imaging array on a gimbal. Ablate replaces it
with a full-crown histotripsy shell:
  * a spherical-cap element frame (radius SHELL_R to the element faces, SHELL_HALF_ANGLE
    from its axis), centred on the tumour so the geometric focus sits in the tumour,
  * several hundred 9 mm, 500 kHz PZT elements (matching layer, PZT, backing) on the
    frame, with keep-out holes where the EEG electrodes pass through,
  * electrode sleeves: sealed tubes that carry each EEG electrode's cable through the
    water and out of the shell, so the full 64-channel cap keeps working,
  * a degassed, deionised water bladder between the elements and the scalp, closed by a
    silicone skirt that seals on the head, with inlet/outlet ports,
  * six 128-channel connector modules (v3.1; was four) (kilovolt pulsers + T/R switches live in an
    external driver rack), a cable trunk, an EEG/T-R pod, and a bed-side support arm,
  * the anatomical head (fsaverage) with a 30 mm tumour, a 5 mm margin and the 2 x 5 mm
    histotripsy focus.

Same coordinate system as v2: mm, fsaverage MRI space, +X right, +Y nose, +Z up.
Run:  python sonic_eeg_ablate.py   (needs head_v2.npz from head_v2.py)
Every dimension lives in the PARAMETERS block; keep the shell numbers in step with
sonic-eeg-code/ablate/ablate_common.py.
"""
import json, math, os, time
import numpy as np
import cadquery as cq
import trimesh
import manifold3d as mf

import sonic_eeg_device as base
from sonic_eeg_device import (HM, add, PARTS, STEP_NAMES, C, V, nrm, cyl, rbox, frame_loc, tube,
                              eeg_positions, electrode_parts, dir_point, to_mf, from_mf, step,
                              GEL_H, PELLET_H, BODY_H, CABLE_D)

# ============================================================
# PARAMETERS
# ============================================================
TUMOR_CENTER = (32.0, -14.0, 40.0)   # mm, right fronto-parietal white matter (snapped into the brain)
TUMOR_D, MARGIN = 30.0, 5.0
SHELL_R = 120.0                      # mm, focus to element faces
SHELL_HALF_ANGLE = 75.0              # deg (v3.1: was 70; reaches lower for more active area)
EL_D, EL_PITCH = 10.0, 10.5          # element diameter, spacing on the shell (v3.1: was 9.0; 0.5 mm gap)
MATCH_T, PZT_T, BACK_T = 1.5, 4.0, 10.0
FRAME_T = 8.0                        # composite element frame behind the backing
EEG_HOLE_R = 1.0                     # v3.1: clearance (mm) between a sleeve wall and the nearest element edge
SLEEVE_OD, SLEEVE_ID = 12.0, 8.0     # v3.1: was 20/16; only the electrode cable runs through
SKIRT_T = 3.0
MIN_WATER_GAP = 8.0
FOCUS_W, FOCUS_L = 1.8, 4.5          # v3.1 Rayleigh check (was 2.0 x 5.0 from A01)
N_MODULES = 6                        # v3.1: was 4; 768 channels for the bigger array
ARM_LEN = 260.0
STAGE_TRAVEL = 20.0                  # v3.1: mm each way, XYZ positioner (covers a 30 mm tumour + 5 mm margin)
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out_ablate")
base.OUT = OUT

C.update(tumor=(0.55, 0.20, 0.75, 0.85), margin=(0.75, 0.55, 0.95, 0.25), water=(0.35, 0.65, 0.95, 0.22),
         silicone=(0.85, 0.88, 0.90, 0.65), hv=(0.85, 0.20, 0.15, 1), sleeve=(0.92, 0.92, 0.95, 1))
INFO = {}
POCKET_R = {}                        # v4.1 hook: per-electrode dry-pocket radius in the water (default 8 mm)


def rot_z_to(axis):
    axis = nrm(axis); zc = np.array([0, 0, 1.0]); v = np.cross(zc, axis); s = np.linalg.norm(v); c = zc @ axis
    if s < 1e-9:
        return np.eye(3) if c > 0 else np.diag([1.0, -1, -1])
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx * ((1 - c) / s ** 2)


def fib_dirs(n):
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n); th = np.pi * (1 + 5 ** 0.5) * i
    return np.c_[np.sin(phi) * np.cos(th), np.sin(phi) * np.sin(th), np.cos(phi)]


# ============================================================
# 1. TARGET: tumour, margin, focus, beam cone
# ============================================================
def solve_target():
    H = HM()
    T = np.array(TUMOR_CENTER, float)
    brain = H.mesh("pial_r") if T[0] > 0 else H.mesh("pial_l")
    if not brain.contains([T])[0]:
        k = np.argmin(np.linalg.norm(brain.vertices - T, axis=1))
        T = brain.vertices[k] - brain.vertex_normals[k] * (TUMOR_D / 2 + 3)
        print("tumour centre snapped into the brain:", T.round(1))
    axis = nrm(T - H.c0)
    # clearance: farthest scalp point inside the cone must sit MIN_WATER_GAP inside the shell
    sc = H.scalp.vertices; d = sc - T; r = np.linalg.norm(d, axis=1)
    inside = (d @ axis) / r >= math.cos(math.radians(SHELL_HALF_ANGLE))
    need = r[inside].max() + MIN_WATER_GAP + MATCH_T
    R = max(SHELL_R, need)
    print(f"tumour {T.round(1)}, axis {axis.round(3)}, farthest scalp in cone {r[inside].max():.1f} mm -> shell R {R:.1f} mm")
    INFO.update(tumor=T.tolist(), axis=axis.tolist(), shell_R=R, scalp_max_in_cone=float(r[inside].max()))
    return T, axis, R


def build_target(T, axis, R):
    tum = trimesh.creation.icosphere(4, TUMOR_D / 2); tum.apply_translation(T)
    # a little lumpy, like a real tumour
    rng = np.random.default_rng(3); n_ = tum.vertex_normals
    tum.vertices += n_ * (rng.normal(0, 0.9, len(tum.vertices)))[:, None]
    trimesh.smoothing.filter_taubin(tum, iterations=6)
    add("target_tumour_30mm", tum, C["tumor"], "target", step(40, "Brain: tumour, margin and focus"), (0, 0, 1), 0, "matte")
    mar = trimesh.creation.icosphere(3, TUMOR_D / 2 + MARGIN); mar.apply_translation(T)
    add("target_treatment_margin_5mm", mar, C["margin"], "target", 40, (0, 0, 1), 0, "glass")
    foc = trimesh.creation.icosphere(3, 1.0); foc.apply_scale([FOCUS_W / 2, FOCUS_W / 2, FOCUS_L / 2])
    M = np.eye(4); M[:3, :3] = rot_z_to(axis); M[:3, 3] = T; foc.apply_transform(M)
    add("target_histotripsy_focus", foc, C["focus"], "target", 40, (0, 0, 1), 0, "plastic")
    cone = trimesh.creation.cone(R * math.sin(math.radians(SHELL_HALF_ANGLE)) * 0.98,
                                 R * math.cos(math.radians(SHELL_HALF_ANGLE)) * 0.98, sections=96)
    M = np.eye(4); M[:3, :3] = rot_z_to(-axis); M[:3, 3] = T + axis * R * math.cos(math.radians(SHELL_HALF_ANGLE)) * 0.98
    cone.apply_transform(M)
    add("target_beam_envelope", cone, (1.0, 0.55, 0.15, 0.10), "target", 40, (0, 0, 1), 0, "glass")


# ============================================================
# 2. EEG: full 64-channel cap; electrodes under the shell get sleeves
# ============================================================
def build_eeg(T, axis, R):
    H = HM(); pos = eeg_positions(); ep = electrode_parts()
    holes, info, under = [], [], []
    cosA = math.cos(math.radians(SHELL_HALF_ANGLE))
    for n, u in pos.items():
        p, nn = dir_point(u)
        up = nrm(np.array([0, 0, 1.0]) - nn * nn[2]) if abs(nn[2]) < 0.97 else np.array([0, 1.0, 0])
        loc = frame_loc(p, nn, up)
        col = C["eref"] if n == "FCz" else (C["egnd"] if n == "AFz" else C["ebody"])
        tag = f"eeg_{n}"
        add(f"{tag}_active_housing", ep["body"].moved(loc), col, "eeg", step(31, "Lift out active electrodes"), nn, 90)
        add(f"{tag}_agcl_pellet", ep["pellet"].moved(loc), C["pellet"], "eeg", 31, nn, 90, "metal")
        add(f"{tag}_gel", ep["gel"].moved(loc), C["gel"], "eeg", step(32, "Wipe electrolyte gel"), nn, 60, "glass")
        add(f"{tag}_holder", ep["holder"].moved(loc), C["holder"], "eeg", step(33, "Pop out cap grommets"), nn, 45)
        d = p - T; under_shell = (d @ axis) / np.linalg.norm(d) >= cosA - 0.02
        top = p + nn * (GEL_H + PELLET_H + BODY_H)
        if under_shell:
            u_r = nrm(d)                                                   # radial from the focus
            under.append((n, p, nn, u_r))
            end = T + u_r * (R + BACK_T + PZT_T + FRAME_T + 18)
            r0 = np.linalg.norm(top - T) + 6
            r1 = np.linalg.norm(end - T)
            pts = [top, top + nn * 3] + [T + u_r * r for r in np.linspace(r0, r1, max(3, int((r1 - r0) / 8)))]
        else:
            rim = T + axis * R * cosA
            out_dir = nrm((p - rim) - ((p - rim) @ axis) * axis)
            pts = [top, top + nn * 10, p + nn * 24 + out_dir * 6]
        try:
            add(f"{tag}_cable", tube(pts, CABLE_D, min_gap=2.0), C["cable"], "eeg", step(30, "Unplug electrode cables"), (0, 0, 1), 140)
        except Exception as e:
            print("cable failed", n, e)
        holes.append((p, nn))
        info.append(dict(name=n, x=round(p[0], 2), y=round(p[1], 2), z=round(p[2], 2), under_shell=bool(under_shell)))
    far = dict(p_s=H.c0 + np.array([0, 0, -600.0]), n_s=np.array([0, 0, 1.0]))  # v2 cap had an array window; none now
    cap = base.cap_mesh(far, holes)
    add("eeg_textile_cap", cap, C["cap"], "eeg", step(34, "Pull off EEG cap"), (0, 0.15, 1), 220, "matte")
    return info, under


# ============================================================
# 3. THERAPY SHELL: element frame, elements, sleeves
# ============================================================
def element_layout(T, axis, R, under):
    Rm = rot_z_to(axis); cosA = math.cos(math.radians(SHELL_HALF_ANGLE))
    area = 2 * math.pi * R ** 2 * (1 - cosA)
    n_el = int(area / (EL_PITCH ** 2 * math.sqrt(3) / 2))
    d = fib_dirs(int(n_el / ((1 - cosA) / 2)) + 1) @ Rm.T
    d = d[d @ axis >= cosA - 1e-9]
    # keep elements EL_D/2 + 2 mm inside the rim
    d = d[d @ axis >= math.cos(math.radians(SHELL_HALF_ANGLE) - (EL_D / 2 + 2) / R)]
    keep = np.ones(len(d), bool)
    for (_, _, _, u_r) in under:
        keep &= np.linalg.norm(d * R - u_r * R, axis=1) > SLEEVE_OD / 2 + EEG_HOLE_R + EL_D / 2
    d = d[keep]
    print(f"{len(d)} elements on the shell ({len(under)} EEG sleeves)")
    return d


def build_shell(T, axis, R, under):
    dirs = element_layout(T, axis, R, under)
    INFO["n_elements"] = int(len(dirs))
    Rm = rot_z_to(axis)
    # export layout in canonical shell coords (axis = +z, focus at origin) for the simulations
    loc_d = dirs @ Rm
    with open(os.path.join(OUT, "cad_element_layout.csv"), "w") as f:
        f.write("id,x_mm,y_mm,z_mm,nx,ny,nz\n")
        for i, u in enumerate(loc_d):
            f.write(f"{i},{u[0]*R:.3f},{u[1]*R:.3f},{u[2]*R:.3f},{-u[0]:.5f},{-u[1]:.5f},{-u[2]:.5f}\n")
    match, pzt, back = [], [], []
    for u in dirs:
        o = T + u * R                                   # element face centre
        loc = frame_loc(o, u, np.cross(u, [0.3, 0.5, 0.8]))   # local +z = outward (away from focus)
        match.append(cyl(EL_D / 2, MATCH_T).moved(loc))
        pzt.append(cyl(EL_D / 2, PZT_T, (0, 0, MATCH_T)).moved(loc))
        back.append(cyl(EL_D / 2 + 0.3, BACK_T, (0, 0, MATCH_T + PZT_T)).moved(loc))
    out_ax = axis
    add("array_matching_layers", cq.Compound.makeCompound(match), C["match"], "therapy_array", step(17, "Matching layers"), -out_ax, 60)
    add("array_pzt_elements", cq.Compound.makeCompound(pzt), C["pzt"], "therapy_array", step(16, f"{len(dirs)} PZT elements (500 kHz)"), -out_ax, 85)
    add("array_backing_blocks", cq.Compound.makeCompound(back), C["backing"], "therapy_array", step(15, "Backing blocks"), -out_ax, 110)

    # element frame: spherical shell R1..R2, cut flat at the rim
    R1 = R + MATCH_T + PZT_T + BACK_T; R2 = R1 + FRAME_T
    lat = 90 - SHELL_HALF_ANGLE
    frame = cq.Solid.makeSphere(R2, V(*T), V(*axis), lat, 90, 360).cut(cq.Solid.makeSphere(R1, V(*T), V(*axis), -90, 90, 360))
    cutters = []
    for (_, _, _, u_r) in under:
        cutters.append(cyl(SLEEVE_OD / 2 + 0.5, 60, tuple(T + u_r * (R1 - 20)), tuple(u_r)))
    if cutters:
        frame = frame.cut(cq.Compound.makeCompound(cutters))
    # rim flange + stiffening ribs
    rimc = T + axis * R2 * math.cos(math.radians(SHELL_HALF_ANGLE))
    rr = R2 * math.sin(math.radians(SHELL_HALF_ANGLE))
    fl = cq.Solid.makeCylinder(rr + 10, 6, V(*(rimc - axis * 6)), V(*axis)).cut(
        cq.Solid.makeCylinder(rr - 14, 8, V(*(rimc - axis * 7)), V(*axis)))
    add("shell_element_frame", frame, C["carbon"], "shell", step(14, "Element frame (carbon composite)"), axis, 220)
    add("shell_rim_flange", fl, C["anod"], "shell", step(13, "Rim flange"), axis, 200)

    # sleeves: from 2 mm above each under-shell electrode to the outside of the frame
    sl = []
    for (n, p, nn, u_r) in under:
        a = p + nn * (GEL_H + PELLET_H + BODY_H + 1.5)
        L = (R2 + 4) - np.linalg.norm(a - T)
        s_ = cyl(SLEEVE_OD / 2, L, tuple(a), tuple(u_r)).cut(cyl(SLEEVE_ID / 2, L + 2, tuple(a - u_r), tuple(u_r)))
        sl.append(s_)
    if sl:
        add("eeg_sleeves_sealed", cq.Compound.makeCompound(sl), C["sleeve"], "coupling", step(22, "EEG sleeves"), axis, 150)
    INFO.update(R1=R1, R2=R2)
    return R1, R2, dirs


# ============================================================
# 4. COUPLING: water bladder + silicone skirt + ports
# ============================================================
def build_coupling(T, axis, R, under):
    H = HM(); cosA = math.cos(math.radians(SHELL_HALF_ANGLE)); sinA = math.sin(math.radians(SHELL_HALF_ANGLE))
    sph = mf.Manifold.sphere(R, 128).translate(tuple(map(float, T)))
    # keep the half-space above the rim plane (box aligned with the axis)
    Rm = rot_z_to(axis)
    blk = trimesh.creation.box([4 * R, 4 * R, 2 * R])
    M = np.eye(4); M[:3, :3] = Rm; M[:3, 3] = T + axis * (R * cosA + R); blk.apply_transform(M)
    water = sph ^ to_mf(blk)
    scalp = trimesh.Trimesh(H.d["scalp_outer_v"], H.d["scalp_outer_f"], process=True)
    water = water - to_mf(scalp)
    for (nm_, p, nn, u_r) in under:
        c = trimesh.creation.cylinder(radius=SLEEVE_OD / 2, height=2 * R, sections=32)
        c.apply_transform(trimesh.geometry.align_vectors([0, 0, 1], u_r)); c.apply_translation(T + u_r * R * 0.9)
        e = trimesh.creation.cylinder(radius=POCKET_R.get(nm_, 8.0), height=40, sections=24)
        e.apply_transform(trimesh.geometry.align_vectors([0, 0, 1], nn)); e.apply_translation(p)
        water = water - to_mf(c) - to_mf(e)
    wm = from_mf(water)
    parts = wm.split(only_watertight=False)
    wm = max(parts, key=lambda m: m.volume if m.is_volume else m.area)
    INFO["water_volume_ml"] = round(abs(wm.volume) / 1000, 1)
    add("coupling_degassed_water", wm, C["water"], "coupling", step(35, "Drain degassed water"), axis, 0, "glass")

    # skirt: ring from the rim (radius R at the rim angle) down to the scalp along the same rays
    ang = np.linspace(0, 2 * math.pi, 120, endpoint=False)
    e1 = Rm[:, 0]; e2 = Rm[:, 1]
    rim, scl = [], []
    for a in ang:
        u = cosA * axis + sinA * (math.cos(a) * e1 + math.sin(a) * e2)
        rim.append(T + u * (R + MATCH_T + PZT_T + BACK_T))
        scl.append(H.ray(u, 0.5, origin=T))
    rim, scl = np.array(rim), np.array(scl)
    rings = [scl + (scl - T) / np.linalg.norm(scl - T, axis=1)[:, None] * 0.0]
    for k in range(1, 6):
        rings.append(scl + (rim - scl) * k / 5)
    Vin = np.vstack(rings)
    # thicken outward (away from the axis)
    out = []
    for r_ in rings:
        rad = (r_ - T) - ((r_ - T) @ axis)[:, None] * axis
        out.append(r_ + rad / np.linalg.norm(rad, axis=1)[:, None] * SKIRT_T)
    Vout = np.vstack(out)
    n = len(ang); F = []
    for k in range(len(rings) - 1):
        for i in range(n):
            a_, b_ = k * n + i, k * n + (i + 1) % n
            c_, d_ = (k + 1) * n + i, (k + 1) * n + (i + 1) % n
            F += [[a_, c_, b_], [b_, c_, d_]]
    F = np.array(F); m = len(Vin)
    faces = [F, F[:, ::-1] + m]
    for k in (0, len(rings) - 1):
        for i in range(n):
            a_, b_ = k * n + i, k * n + (i + 1) % n
            faces.append(np.array([[a_, b_, b_ + m], [a_, b_ + m, a_ + m]]))
    skirt = trimesh.Trimesh(np.vstack([Vin, Vout]), np.vstack(faces), process=True); skirt.fix_normals()
    add("coupling_silicone_skirt", skirt, C["silicone"], "coupling", step(36, "Peel silicone skirt"), axis, 120, "glass")
    # ports: inlet low at the back, outlet high at the front of the rim
    ports = []
    for a, nm in ((math.pi, "inlet"), (0.0, "outlet")):
        u = math.cos(math.radians(SHELL_HALF_ANGLE - 6)) * axis + math.sin(math.radians(SHELL_HALF_ANGLE - 6)) * (math.cos(a) * e1 + math.sin(a) * e2)
        o = T + u * (R + MATCH_T + PZT_T + BACK_T)
        ports.append(cyl(4.5, 40, tuple(o), tuple(u)).cut(cyl(3.0, 42, tuple(o - u), tuple(u))))
        hose = tube([o + u * 38, o + u * 55 + axis * 10, o + u * 62 + axis * 45], 9.0, 6.0)
        add(f"coupling_hose_{nm}", hose, (0.75, 0.85, 0.95, 0.8), "coupling", step(23, "Water hoses"), u, 120, "glass")
    add("coupling_water_ports", cq.Compound.makeCompound(ports), C["steel"], "coupling", 23, axis, 100, "metal")


# ============================================================
# 5. ELECTRONICS + SUPPORT
# ============================================================
def build_electronics(T, axis, R2):
    Rm = rot_z_to(axis); e1, e2 = Rm[:, 0], Rm[:, 1]
    mods, trunks = [], []
    hub = T + axis * (R2 + 40)
    for k in range(N_MODULES):
        a = math.radians(45 + 360 * k / N_MODULES)
        u = math.cos(math.radians(38)) * axis + math.sin(math.radians(38)) * (math.cos(a) * e1 + math.sin(a) * e2)
        o = T + u * R2
        loc = frame_loc(o, u, axis - (axis @ u) * u + 1e-6)
        body = rbox(70, 46, 20, 5, 0).fuse(rbox(30, 12, 8, 2, 20))           # module + connector
        add(f"hv_connector_module_{k+1}_128ch", body.moved(loc), C["hv"], "electronics", step(10, "128-ch connector modules"), u, 120)
        trunks.append(tube([o + u * 28, o + u * 60 + axis * 20, hub + (o - hub) * 0.1], 14.0))
    add("hv_coax_trunks", cq.Compound.makeCompound(trunks), C["cable"], "electronics", step(9, "Coax trunks to the driver rack"), axis, 160)
    hubloc = frame_loc(T + axis * R2, axis, e2)
    hubs = cyl(34, 36, (0, 0, -2)).fuse(cyl(20, 30, (0, 0, 34)))
    add("support_hub", hubs.moved(hubloc), C["anod"], "support", step(8, "Support hub"), axis, 200)
    # v3.1: 3-axis positioning stage between the hub and the arm. Electronic steering loses ~25% of
    # the focal gain 20 mm off-centre, so the stage moves the whole shell in 10 mm blocks across the
    # tumour (+/- STAGE_TRAVEL) and electronic steering only fills in +/- 5 mm inside each block.
    z0 = 64.0
    plates = [rbox(120, 120, 14, 6, z0), rbox(110, 110, 12, 6, z0 + 16), rbox(100, 100, 12, 6, z0 + 30)]
    rails = [rbox(8, 112, 3, 1, z0 + 14).translate((dx, 0, 0)) for dx in (-40, 40)] + \
            [rbox(102, 8, 3, 1, z0 + 28).translate((0, dy, 0)) for dy in (-35, 35)]
    motors = [cyl(12, 34, (60, 0, z0 + 7), (1, 0, 0)), cyl(12, 34, (0, 55, z0 + 22), (0, 1, 0)),
              cyl(12, 34, (35, 35, z0 + 42))]
    stage = plates[0]
    for s_ in plates[1:] + rails: stage = stage.fuse(s_)
    add("support_xyz_positioner", stage.moved(hubloc), C["alu"], "support", step(8, "XYZ positioner"), axis, 220, "metal")
    add("support_positioner_motors", cq.Compound.makeCompound([m_.moved(hubloc) for m_ in motors]), C["anod"], "support", 8, axis, 230)
    arm_pts = [T + axis * (R2 + z0 + 50), T + axis * (R2 + 200) - e2 * 40, T + axis * (R2 + 220) - e2 * ARM_LEN]
    add("support_arm", tube(arm_pts, 40.0, 32.0), C["alu"], "support", step(7, "Bed-side support arm"), -e2, 260, "metal")
    pod = rbox(90, 70, 26, 8, 0).cut(rbox(80, 60, 30, 6, 3))
    lid = rbox(90, 70, 3, 8, 26)
    u_p = nrm(math.cos(math.radians(22)) * axis + math.sin(math.radians(22)) * (-e2))
    ploc = frame_loc(T + u_p * R2, u_p, e1)
    add("pod_eeg_amp_and_blanking", pod.moved(ploc), C["anod"], "electronics", step(11, "EEG amplifier + blanking pod"), axis, 140)
    add("pod_lid", lid.moved(ploc), C["anod"], "electronics", step(12, "Pod lid"), axis, 160)


def main():
    t0 = time.time()
    os.makedirs(OUT, exist_ok=True)
    print("head ..."); base.build_head()
    T, axis, R = solve_target()
    print("target ..."); build_target(T, axis, R)
    print("eeg ..."); info, under = build_eeg(T, axis, R)
    print("shell ..."); R1, R2, dirs = build_shell(T, axis, R, under)
    print("coupling ..."); build_coupling(T, axis, R, under)
    print("electronics ..."); build_electronics(T, axis, R2)
    print(f"built {len(PARTS)} parts in {time.time()-t0:.0f}s")
    INFO.update(under_shell_electrodes=[u[0] for u in under])
    meta = dict(parts=[{k: v for k, v in p.items() if k != "shape"} for p in PARTS], steps=STEP_NAMES, electrodes=info,
                ablate={k: (v if not isinstance(v, np.ndarray) else v.tolist()) for k, v in INFO.items()},
                transducer=dict(focus=INFO["tumor"], axis=INFO["axis"],
                                face_center=list(np.array(INFO["tumor"]) + np.array(INFO["axis"]) * INFO["shell_R"])))
    return meta


if __name__ == "__main__":
    meta = main()
    with open(os.path.join(OUT, "parts_meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
