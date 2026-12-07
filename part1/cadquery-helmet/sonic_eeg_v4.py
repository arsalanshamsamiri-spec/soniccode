"""
SONIC-EEG v4: one helmet for skull mapping, fUSI, TI stimulation, EEG and histotripsy
=====================================================================================

Built on top of SONIC-EEG-Ablate v3.1 (sonic_eeg_ablate.py, unchanged). The therapy shell keeps
exactly the same 594 elements in the same places, so every simulation that reads
cad_element_layout.csv stays valid. v4 adds:

  1. Dual-band element stack.  A 0.3 mm broadband (1-3 MHz, centre 2 MHz) PVDF-TrFE film on the
     front of every 500 kHz element. It is nearly transparent at 500 kHz and gives each element a
     high-frequency pulse-echo channel. Uses: skull mapping before treatment (outer/inner table
     echoes, ~0.4 mm axial resolution vs ~1.5 mm at 500 kHz), passive cavitation detection during
     histotripsy and BBB opening, and sparse volumetric Doppler of microbubbles under the shell.
  2. Two temporal-window fUSI probes (left/right). 2 MHz row-column arrays (128 + 128 elements,
     0.25 mm pitch, 32 x 32 mm aperture), for volumetric functional ultrasound through the
     thinnest part of the skull. Each sits on a lockable ball-joint arm from a carbon headband,
     with a 6 mm hydrogel pad and a 3-sphere optical tracker so its images register to the
     helmet frame.
  3. Temporal-interference (TI) stimulation. 16 high-definition carbon-rubber electrodes at free
     10-05 positions between the EEG electrodes, outside the water shell. A 4-channel isolated
     current source (pod on the headband) drives any 2 pairs at f and f + df (1-5 kHz carriers).
     The same electrodes can deliver tACS / tDCS.
  4. EEG: the v3.1 64-channel cap (14 electrodes run through sealed sleeves in the shell). The cap
     gets extra openings for the TI electrodes and the two fUSI windows.
  5. Neuronavigation: a 4-sphere optical reference star on the support hub, so the helmet, the
     fUSI probes and the patient's head all live in one tracked coordinate frame.
  6. Electronics: two 384:128 receive multiplexer modules for the PVDF layer, a fUSI front-end
     module per probe, and the TI stimulator pod.

Coordinates as before: mm, fsaverage MRI space, +X right, +Y nose, +Z up.
Run:  python sonic_eeg_v4.py   (needs head_v2.npz from head_v2.py)
"""
import json, math, os, time
import numpy as np
import cadquery as cq
import trimesh

import sonic_eeg_device as base
import sonic_eeg_ablate as A
from sonic_eeg_device import (HM, add, PARTS, STEP_NAMES, C, V, nrm, cyl, rbox, frame_loc, tube,
                              eeg_positions, dir_point, to_mf, from_mf, step, HOLDER_ID)

# ============================================================
# PARAMETERS (v4 additions; therapy-shell parameters live in sonic_eeg_ablate.py)
# ============================================================
# --- dual-band element stack ---
PVDF_T = 0.3                    # mm PVDF-TrFE film + electrode on each element face (2 MHz band)
PVDF_F0_MHZ = 2.0
N_RX_MUX = 2                    # 384:128 receive multiplexer modules (594 film channels -> 256 DAQ ch)

# --- fUSI probes (temporal acoustic windows) ---
FUSI_F0_MHZ = 1.2               # v4.1: was 2.0. F2 sim: 2 MHz only reaches shallow cortex through the
                                # temporal window; 1.0-1.5 MHz keeps ~7-10% detectable change to 60-80 mm
FUSI_N_ROW, FUSI_N_COL = 64, 64 # v4.1: was 128 + 128 (one probe = 128 ch, so both run on the 256-ch system)
FUSI_PITCH = 0.5                # mm  (v4.1: was 0.25; ~lambda/2.5 at 1.2 MHz, lambda = 1.28 mm)
FUSI_AP = FUSI_N_ROW * FUSI_PITCH   # 32 mm aperture
# v4.1b (F1 resolution study): dual-frequency stack in the same footprint. A 2 MHz row-column layer
# (85 + 85 at 0.375 mm, >=70% bandwidth, coded excitation) sits in front of the 1.2 MHz layer:
# 2 MHz for 1.8 x 0.9 mm detail in cortex within ~40 mm, 1.2 MHz for depth (60-80 mm).
FUSI_HI_F0_MHZ = 2.0
FUSI_HI_N = 85
FUSI_HI_PITCH = 0.375           # mm (85 x 0.375 = 31.9 mm)
FUSI_HI_T, FUSI_LO_T = 0.6, 1.2 # mm layer thicknesses in the model
FUSI_HOUSING = (44.0, 44.0, 34.0)   # mm W x D x H probe body
FUSI_PAD_T = 6.0                # mm hydrogel pad
FUSI_WINDOW_OFFSET = np.array([0.0, 15.0, 20.0])  # mm from tragus (LPA/RPA) to window centre
FUSI_MIN_EEG_GAP = 30.0         # mm centre of probe to nearest EEG electrode

# --- headband (carries fUSI arms, TI pod, cable routing) ---
BAND_OFFSET = 34.0              # mm band centreline above the scalp (clears electrodes)
BAND_OD, BAND_ID = 12.0, 9.0    # mm carbon tube

# --- TI electrodes ---
N_TI = 16
TI_PAD_D, TI_PAD_T = 20.0, 2.0      # mm carbon-rubber pad
TI_SPONGE_T = 3.0                   # mm saline sponge / gel layer
TI_HOUSING_OD, TI_HOUSING_H = 24.0, 9.0
TI_MIN_EEG_GAP = 21.0               # mm centre-to-centre to any EEG electrode
TI_SHELL_MARGIN_DEG = 6.0           # stay this far outside the therapy cone (water shell)
# v4.1 (N2 sim): hybrid EEG + stimulation electrodes at these EEG sites restore target field strength
# (hippocampus 0.48 -> 0.65 V/m, putamen 0.31 -> 0.57, amygdala 0.33 -> 0.61). Each records EEG and can
# switch to stimulation; T7 / T8 get 20 mm hybrid pads on the fUSI probe rims.
HYBRID_SITES = ["FC5", "FC6", "FCz", "TP7", "TP8", "P7", "P8"]
HYBRID_RIM = ["T7", "T8"]
HYBRID_POCKET_R = 13.0              # mm dry pocket in the water for an under-shell hybrid pad (FCz)

# --- navigation ---
NAV_SPHERE_D = 11.5             # mm passive retro-reflective marker spheres
NAV_ARM = 55.0

C.update(fusi=(0.93, 0.94, 0.96, 1), fusi_face=(0.20, 0.55, 0.85, 1), pvdf=(0.30, 0.75, 0.70, 1),
         ti=(0.95, 0.60, 0.10, 1), ti_pad=(0.12, 0.12, 0.12, 1), sponge=(0.95, 0.85, 0.55, 1),
         band=(0.14, 0.14, 0.15, 1), nav=(0.92, 0.92, 0.92, 1), mux=(0.15, 0.45, 0.75, 1), hybrid=(0.90, 0.30, 0.55, 1), fusi_hi=(0.35, 0.80, 0.95, 1))
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out_v4")
A.OUT = OUT; base.OUT = OUT
V4 = {}


def angle_from_axis(p, T, axis):
    d = p - T; return math.degrees(math.acos(np.clip(d @ axis / np.linalg.norm(d), -1, 1)))


# ============================================================
# 1. DUAL-BAND FILM on every therapy element
# ============================================================
def build_pvdf_layer(T, axis, R, dirs):
    films = []
    for u in dirs:
        o = T + u * R
        loc = frame_loc(o, u, np.cross(u, [0.3, 0.5, 0.8]))
        films.append(cyl(A.EL_D / 2, PVDF_T, (0, 0, -PVDF_T)).moved(loc))
    add("array_pvdf_2MHz_imaging_film", cq.Compound.makeCompound(films), C["pvdf"], "therapy_array",
        step(18, "2 MHz PVDF imaging film (skull map + cavitation)"), -axis, 40)
    V4.update(pvdf_channels=int(len(dirs)), pvdf_f0_MHz=PVDF_F0_MHZ, pvdf_t_mm=PVDF_T)


# ============================================================
# 2. fUSI probes at the temporal windows
# ============================================================
def eeg_points():
    return {n: dir_point(u)[0] for n, u in eeg_positions().items()}


def place_fusi(side, T, axis):
    """centre each probe on the temporal acoustic window (15 mm forward, 20 mm up from the tragus).
    The probe footprint covers T7 / T8, so those two cap electrodes move onto the probe rim
    (a spring-loaded Ag/AgCl pin in the probe flange), and the EEG stays at 64 channels."""
    H = HM()
    f = H.lpa if side == "L" else H.rpa
    p, n = dir_point(nrm(f + FUSI_WINDOW_OFFSET - H.c0))
    up = nrm(np.array([0, 0, 1.0]) - n * n[2]); xh = np.cross(up, n)
    hit = []
    for nm, e in eeg_points().items():
        d = e - p; lx, ly = abs(d @ xh), abs(d @ up)
        if lx < FUSI_HOUSING[0] / 2 + 8 and ly < FUSI_HOUSING[1] / 2 + 8 and np.linalg.norm(d) < 60: hit.append((nm, e))
    print(f"fUSI {side}: centre {p.round(1)}, {angle_from_axis(p, T, axis):.0f} deg from therapy axis, "
          f"EEG under the footprint: {[h[0] for h in hit]}")
    return p, n, hit


def fusi_probe(side, p, n, moved):
    W, D, Hh = FUSI_HOUSING
    up = nrm(np.array([0, 0, 1.0]) - n * n[2])
    loc = frame_loc(p + n * FUSI_PAD_T, n, up)              # local z = outward, z=0 on the probe face
    pad = (cq.Workplane("XY").rect(FUSI_AP + 6, FUSI_AP + 6).extrude(-FUSI_PAD_T)
           .edges("|Z").fillet(4).val())
    face_hi = cq.Workplane("XY").rect(FUSI_AP, FUSI_AP).extrude(FUSI_HI_T).val()                      # 2 MHz layer (front)
    face = cq.Workplane("XY").workplane(offset=FUSI_HI_T).rect(FUSI_AP, FUSI_AP).extrude(FUSI_LO_T).val()  # 1.2 MHz layer
    lens = (cq.Workplane("XY").rect(W, D).extrude(3.0).edges("|Z").fillet(6).val())
    body = (cq.Workplane("XY").workplane(offset=3.0).rect(W, D).workplane(offset=Hh - 6)
            .rect(W - 8, D - 8).loft().val())
    body = body.fuse(cq.Workplane("XY").workplane(offset=Hh - 3).rect(W - 8, D - 8).extrude(4)
                     .edges(">Z").fillet(1.5).val())
    grip = [cq.Workplane("XY").workplane(offset=8 + 5 * k).rect(W + 1.2, D + 1.2).extrude(1.2)
            .edges("|Z").fillet(6).val() for k in range(3)]
    for g in grip: body = body.fuse(g)
    strain = cyl(5.5, 22, (0, 0, Hh - 1)).fuse(cyl(4.0, 30, (0, 0, Hh + 15)))
    # ball joint on the back-top corner (rim EEG pins take the front, top and bottom edges)
    xh = np.cross(up, n); post = nrm(np.array([0, -1.0, 0]) - n * n[1]); bd = nrm(up + post)
    bx, by = float(bd @ xh), float(bd @ up); s_ = 1.0 / max(abs(bx), abs(by))
    bpos = (bx * (W / 2 * s_ + 12), by * (D / 2 * s_ + 12), Hh * 0.55)
    ball = cq.Solid.makeSphere(9.0, V(*bpos))
    stem = cyl(5.0, 18, (bx * (W / 2 * s_ - 4), by * (D / 2 * s_ - 4), Hh * 0.55), (bx, by, 0))
    tag = f"fusi_{side}"
    # rim EEG electrodes for the cap electrodes the probe displaces (flange tab + Ag/AgCl pin)
    rim, hyb_parts = [], []
    for nm, e in moved:
        d = e - p; d = d - (d @ n) * n; d = nrm(d)
        hyb = nm in HYBRID_RIM
        q = p + d * (W / 2 + (10 if hyb else 9))   # hybrid pad housing merges into the probe flange
        qs, qn = dir_point(nrm(q - HM().c0))
        tab_loc = frame_loc(qs, qn, d)
        if hyb:   # 20 mm hybrid EEG/TI pad
            sp, pd, bd, sn = ti_electrode()
            hyb_parts.extend([pd.moved(tab_loc), bd.moved(tab_loc), sp.moved(tab_loc)])
            V4.setdefault("hybrid_eeg_stim", []).append(dict(site=nm, on="fUSI rim", x=round(float(qs[0]), 2), y=round(float(qs[1]), 2), z=round(float(qs[2]), 2)))
        else:
            rim.append(cyl(5.0, 10.0, (0, 0, 1.5)).moved(tab_loc))
            rim.append(cyl(4.0, 1.5).moved(tab_loc))
        V4.setdefault("eeg_on_fusi_rim", []).append(dict(name=nm, x=round(float(qs[0]), 2), y=round(float(qs[1]), 2), z=round(float(qs[2]), 2)))
    if hyb_parts:
        add(f"{tag}_rim_hybrid_eeg_ti_pad", cq.Compound.makeCompound(hyb_parts), C["hybrid"], "stim", step(29, "TI electrodes"), n, 100)
    if rim:
        add(f"{tag}_rim_eeg_electrode", cq.Compound.makeCompound(rim), C["ebody"], "eeg", step(31, "Lift out active electrodes"), n, 100)
    add(f"{tag}_hydrogel_pad", pad.moved(loc), C["hydro"], "imaging", step(26, "fUSI hydrogel pads"), n, 40, "glass")
    add(f"{tag}_rca_aperture_1p2MHz", face.moved(loc), C["fusi_face"], "imaging", step(25, "fUSI probes (1.2 + 2 MHz RCA stack)"), n, 90)
    add(f"{tag}_rca_aperture_2MHz", face_hi.moved(loc), C["fusi_hi"], "imaging", 25, n, 80)
    add(f"{tag}_acoustic_lens", lens.moved(loc), (0.75, 0.80, 0.85, 1), "imaging", 25, n, 95)
    add(f"{tag}_probe_housing", body.fuse(stem).moved(loc), C["fusi"], "imaging", 25, n, 110)
    add(f"{tag}_cable_strain_relief", strain.moved(loc), C["cable"], "imaging", 25, n, 130)
    add(f"{tag}_ball_joint", ball.moved(loc), C["steel"], "imaging", step(24, "fUSI ball-joint arms"), n, 150, "metal")
    # 3-sphere optical tracker on the probe back
    tr = []
    for k, (x, y) in enumerate(((0, 0), (26, 10), (-20, 16))):
        tr.append(cyl(1.5, 24 + 6 * k, (x * 0.5, y * 0.5, Hh)).fuse(cq.Solid.makeSphere(NAV_SPHERE_D / 2, V(x, y, Hh + 24 + 6 * k))))
    add(f"{tag}_optical_tracker", cq.Compound.makeCompound(tr).moved(loc), C["nav"], "nav", step(6, "Optical trackers"), n, 170)
    M = cq.Location(cq.Vector(*bpos))
    return np.array((loc * M).toTuple()[0])


# ============================================================
# 3. HEADBAND (carbon ring above the cap) + fUSI arms
# ============================================================
def ring_tube_mesh(pts, od, sections=24):
    """closed tube mesh around a closed polyline (parallel-transport frames)"""
    pts = np.asarray(pts, float); n = len(pts)
    tng = np.array([nrm(pts[(i + 1) % n] - pts[i - 1]) for i in range(n)])
    ref = nrm(np.cross(tng[0], [0, 0, 1.0]) if abs(tng[0][2]) < 0.9 else np.cross(tng[0], [1.0, 0, 0]))
    frames = []
    for i in range(n):
        ref = nrm(ref - (ref @ tng[i]) * tng[i]); frames.append((ref, np.cross(tng[i], ref)))
    a = np.linspace(0, 2 * math.pi, sections, endpoint=False)
    Vt = np.array([pts[i] + od / 2 * (np.cos(t) * frames[i][0] + np.sin(t) * frames[i][1]) for i in range(n) for t in a])
    F = []
    for i in range(n):
        j = (i + 1) % n
        for k in range(sections):
            k2 = (k + 1) % sections
            F += [[i * sections + k, j * sections + k, j * sections + k2], [i * sections + k, j * sections + k2, i * sections + k2]]
    m = trimesh.Trimesh(Vt, np.array(F), process=True); m.fix_normals(); return m


def band_path(z_hint, T, axis, R2):
    H = HM(); pts = []
    for a in np.linspace(0, 2 * math.pi, 72, endpoint=False):
        u = nrm(np.array([math.cos(a), math.sin(a), z_hint]))
        pts.append(H.ray(u, BAND_OFFSET))
    pts = np.array(pts)
    # check against the therapy shell (frame outer radius R2 inside the cone)
    clash = 0
    for q in pts:
        d = q - T
        if np.linalg.norm(d) < R2 + 12 and angle_from_axis(q, T, axis) < A.SHELL_HALF_ANGLE + 8: clash += 1
    return pts, clash


def build_band(T, axis, R2, balls):
    # choose the band elevation: as high as possible without touching the shell
    best = None
    for zh in np.arange(0.35, -0.25, -0.05):
        pts, clash = band_path(zh, T, axis, R2)
        if clash == 0: best = (zh, pts); break
    if best is None: best = (-0.2, band_path(-0.2, T, axis, R2)[0])
    zh, pts = best
    print(f"headband elevation tan {zh:.2f}")
    # smooth
    for _ in range(6):
        pts = (np.roll(pts, 1, 0) + 2 * pts + np.roll(pts, -1, 0)) / 4
    band = ring_tube_mesh(pts, BAND_OD)
    add("band_carbon_headband", band, C["band"], "imaging", step(27, "Carbon headband"), (0, 0, 1), 260)
    arms = []
    for b in balls:
        k = np.argmin(np.linalg.norm(pts - b, axis=1)); q = pts[k]
        L = float(np.linalg.norm(b - q))
        arms.append(cyl(5.0, L, tuple(q), tuple(nrm(b - q))))      # locking arm, clamp to ball joint
        print(f"fUSI arm length {L:.0f} mm")
        arms.append(cq.Solid.makeSphere(9.5, V(*q)))   # clamp
    add("band_fusi_articulating_arms", cq.Compound.makeCompound(arms), C["alu"], "imaging", 24, (0, 0, 1), 200, "metal")
    V4["band_elevation_tan"] = float(zh)
    return pts


# ============================================================
# 4. TI STIMULATION ELECTRODES
# ============================================================
def choose_ti_sites(T, axis, fusi_pts):
    import mne
    H = HM()
    try:
        mont = mne.channels.make_standard_montage("standard_1005")
    except Exception:
        mont = mne.channels.make_standard_montage("colin27_1005")
    pos = mont.get_positions()["ch_pos"]
    ep_n = eeg_points(); ep = list(ep_n.values())
    cands = []
    for nme, xyz in pos.items():
        if nme in base.EEG64 or nme.startswith(("LPA", "RPA", "Nz", "Iz", "N")) and len(nme) <= 2: continue
        u = nrm(np.asarray(xyz) * 1000.0 - H.c0)
        p, n = dir_point(u)
        if p[2] < H.c0[2] - 8: continue                                  # not on the face / neck
        if p[1] > H.nas[1] - 22 and p[2] < H.nas[2] + 30: continue         # keep off the brow and eyes
        if angle_from_axis(p, T, axis) < A.SHELL_HALF_ANGLE + TI_SHELL_MARGIN_DEG: continue
        if min(np.linalg.norm(p - e) for e in ep) < TI_MIN_EEG_GAP: continue
        if min(np.linalg.norm(p - f) for f in fusi_pts) < FUSI_HOUSING[0] / 2 * 1.41 + TI_HOUSING_OD / 2 + 3: continue
        cands.append((nme, p, n))
    print(len(cands), "free 10-05 sites for TI")
    # farthest-point sampling, seeded with the site nearest the vertex, min spacing 1.2 x housing
    chosen = [min(cands, key=lambda c: -c[1][2])]
    while len(chosen) < N_TI:
        rest = [c for c in cands if all(np.linalg.norm(c[1] - k[1]) > TI_HOUSING_OD * 1.2 for k in chosen)]
        if not rest: break
        chosen.append(max(rest, key=lambda c: min(np.linalg.norm(c[1] - k[1]) for k in chosen)))
    return chosen


def ti_electrode():
    sponge = cyl(TI_PAD_D / 2 + 0.5, TI_SPONGE_T)
    pad = cyl(TI_PAD_D / 2, TI_PAD_T, (0, 0, TI_SPONGE_T))
    z0 = TI_SPONGE_T + TI_PAD_T
    body = (cq.Workplane("XY").workplane(offset=z0).circle(TI_HOUSING_OD / 2).extrude(TI_HOUSING_H)
            .faces(">Z").edges().fillet(3.0).val())
    body = body.cut(cyl(TI_PAD_D / 2 - 1.5, 4, (0, 0, z0 - 1)))   # pad recess
    body = body.fuse(cyl(2.4, 8, (0, 0, z0 + TI_HOUSING_H - 4), (0, 1, 0)))   # cable boss
    snap = cyl(3.0, 2.5, (0, 0, z0 + TI_HOUSING_H - 0.5))
    return sponge, pad, body, snap


def build_ti(T, axis, fusi_pts):
    sites = choose_ti_sites(T, axis, fusi_pts)
    sp, pd, bd, sn = ti_electrode()
    S, P_, B, N_ = [], [], [], []
    info = []
    for nme, p, n in sites:
        up = nrm(np.array([0, 0, 1.0]) - n * n[2]) if abs(n[2]) < 0.97 else np.array([0, 1.0, 0])
        loc = frame_loc(p, n, up)
        S.append(sp.moved(loc)); P_.append(pd.moved(loc)); B.append(bd.moved(loc)); N_.append(sn.moved(loc))
        info.append(dict(site=nme, x=round(float(p[0]), 2), y=round(float(p[1]), 2), z=round(float(p[2]), 2)))
    add("ti_saline_sponges", cq.Compound.makeCompound(S), C["sponge"], "stim", step(28, "TI sponges"), (0, 0, 1), 60, "matte")
    add("ti_carbon_rubber_pads", cq.Compound.makeCompound(P_), C["ti_pad"], "stim", step(29, f"{len(sites)} TI electrodes"), (0, 0, 1), 80, "matte")
    add("ti_electrode_housings", cq.Compound.makeCompound(B), C["ti"], "stim", 29, (0, 0, 1), 100)
    add("ti_snap_connectors", cq.Compound.makeCompound(N_), C["steel"], "stim", 29, (0, 0, 1), 110, "metal")
    print(len(sites), "TI electrodes:", " ".join(s[0] for s in sites))
    V4["ti_electrodes"] = info
    return [(s[1], s[2]) for s in sites]


# ============================================================
# 5. CAP rebuilt with TI + fUSI openings
# ============================================================
def build_hybrid(ti_pts):
    """swap the cap electrode at each HYBRID_SITES position for a 20 mm hybrid EEG / stimulation pad.
    The 16 TI sites stay where the N2 simulation put them; a hybrid pad that would touch one is nudged
    along the scalp until the housings clear by 1 mm."""
    sp, pd, bd, sn = ti_electrode(); out, holes = [], []
    for nm in HYBRID_SITES:
        for suf in ("active_housing", "agcl_pellet", "gel", "holder"):
            for i in [i for i, q in enumerate(PARTS) if q["name"] == f"eeg_{nm}_{suf}"][::-1]: PARTS.pop(i)
        p, n = dir_point(eeg_positions()[nm]); p0 = p
        for _ in range(20):
            q = min(ti_pts, key=lambda t: np.linalg.norm(t - p))
            if np.linalg.norm(q - p) >= TI_HOUSING_OD + 1: break
            away = nrm((p - q) - ((p - q) @ n) * n)
            p, n = dir_point(nrm(p + away * 0.5 - HM().c0))
        if np.linalg.norm(p - p0) > 0.1: print(f"  hybrid {nm} nudged {np.linalg.norm(p - p0):.1f} mm away from a TI pad")
        up = nrm(np.array([0, 0, 1.0]) - n * n[2]) if abs(n[2]) < 0.97 else np.array([0, 1.0, 0])
        loc = frame_loc(p, n, up)
        out += [sp.moved(loc), pd.moved(loc), bd.moved(loc), sn.moved(loc)]
        holes.append((p, n))
        V4.setdefault("hybrid_eeg_stim", []).append(dict(site=nm, on="cap", x=round(float(p[0]), 2), y=round(float(p[1]), 2), z=round(float(p[2]), 2)))
    add("hybrid_eeg_ti_pads", cq.Compound.makeCompound(out), C["hybrid"], "stim", step(29, "TI electrodes"), (0, 0, 1), 90)
    print("hybrid EEG/stim pads at", HYBRID_SITES, "+ fUSI rims", HYBRID_RIM)
    return holes


def rebuild_cap(eeg_holes, ti_holes, fusi):
    old = [i for i, p in enumerate(PARTS) if p["name"] == "eeg_textile_cap"]
    for i in old[::-1]: PARTS.pop(i)
    H = HM()
    far = dict(p_s=H.c0 + np.array([0, 0, -600.0]), n_s=np.array([0, 0, 1.0]))
    cap = base.cap_mesh(far, eeg_holes)
    M = to_mf(cap)
    for p, n in ti_holes:
        c = trimesh.creation.cylinder(radius=TI_PAD_D / 2 + 1, height=30, sections=40)
        c.apply_transform(trimesh.geometry.align_vectors([0, 0, 1], n)); c.apply_translation(p); M = M - to_mf(c)
    for p, n in fusi:
        b = trimesh.creation.box([FUSI_AP + 12, FUSI_AP + 12, 40])
        b.apply_transform(trimesh.geometry.align_vectors([0, 0, 1], n)); b.apply_translation(p); M = M - to_mf(b)
    cap = from_mf(M)
    add("eeg_textile_cap", cap, C["cap"], "eeg", step(34, "Pull off EEG cap"), (0, 0.15, 1), 220, "matte")


# ============================================================
# 6. ELECTRONICS + NAVIGATION
# ============================================================
def build_v4_electronics(T, axis, R2, band_pts):
    Rm = A.rot_z_to(axis); e1, e2 = Rm[:, 0], Rm[:, 1]
    # PVDF receive multiplexers on the shell, between the HV modules
    for k in range(N_RX_MUX):
        a = math.radians(45 + 180 / A.N_MODULES + 360 * (2 * k + 1) / A.N_MODULES)
        u = math.cos(math.radians(26)) * axis + math.sin(math.radians(26)) * (math.cos(a) * e1 + math.sin(a) * e2)
        o = T + u * R2
        loc = frame_loc(o, u, axis - (axis @ u) * u + 1e-6)
        body = rbox(56, 36, 14, 4, 0).fuse(rbox(24, 10, 6, 2, 14))
        add(f"rx_mux_module_{k+1}_384to128", body.moved(loc), C["mux"], "electronics", step(10, "Connector + mux modules"), u, 120)
    # TI stimulator pod on the headband, back left
    H = HM()
    k = np.argmin([(q[1] - H.c0[1]) * 1.0 + (q[0] - H.c0[0]) * 0.6 for q in band_pts]); q = band_pts[k]
    n = nrm(q - H.c0); loc = frame_loc(q + n * (BAND_OD / 2), n, [0, 0, 1])
    pod = rbox(84, 56, 22, 8, 0).cut(rbox(78, 50, 30, 6, 2.5))
    lid = rbox(84, 56, 2.5, 8, 22)
    add("pod_ti_stimulator_4ch", pod.moved(loc), C["ti"], "stim", step(12, "TI stimulator pod"), n, 140)
    add("pod_ti_stimulator_lid", lid.moved(loc), C["anod"], "stim", 12, n, 160)
    # fUSI front-end boxes ride on the headband next to each arm clamp
    # navigation reference star on the support hub
    hub = T + axis * (R2 + 36)
    loc = frame_loc(hub, axis, e1)
    star = cyl(4, NAV_ARM, (0, 0, 0), (1, 0, 0.6))
    c0 = np.array([NAV_ARM * 0.86, 0, NAV_ARM * 0.51 + 4])
    plate = cq.Workplane("XY").workplane(offset=0).rect(70, 50).extrude(4).edges("|Z").fillet(8).val().translate(V(*c0))
    st = [star, plate]
    for (x, y) in ((-28, -18), (28, -18), (-10, 20), (22, 16)):
        st.append(cyl(2, 10, (c0[0] + x, c0[1] + y, c0[2] + 4)))
        st.append(cq.Solid.makeSphere(NAV_SPHERE_D / 2, V(c0[0] + x, c0[1] + y, c0[2] + 14 + NAV_SPHERE_D / 2)))
    add("nav_reference_star", cq.Compound.makeCompound(st).moved(loc), C["nav"], "nav", 6, axis, 180)


def main():
    t0 = time.time(); os.makedirs(OUT, exist_ok=True)
    print("head ..."); base.build_head()
    T, axis, R = A.solve_target()
    print("target ..."); A.build_target(T, axis, R)
    print("fusi placement ...")
    fus, moved = [], []
    for side in ("L", "R"):
        p, n, hit = place_fusi(side, T, axis); fus.append((p, n)); moved.append(hit)
    for hit in moved:
        for nm, _ in hit: eeg_positions().pop(nm, None)     # these move to the probe rim
    print("eeg ..."); info, under = A.build_eeg(T, axis, R)
    print("shell ..."); R1, R2, dirs = A.build_shell(T, axis, R, under)
    print("pvdf ..."); build_pvdf_layer(T, axis, R, dirs)
    A.POCKET_R.update({nm: HYBRID_POCKET_R for nm in HYBRID_SITES})
    print("coupling ..."); A.build_coupling(T, axis, R, under)
    print("electronics ..."); A.build_electronics(T, axis, R2)
    print("fusi ...")
    balls = []
    for side, (p, n), hit in zip(("L", "R"), fus, moved):
        balls.append(fusi_probe(side, p, n, hit))
        V4[f"fusi_{side}"] = dict(center=p.round(2).tolist(), normal=n.round(4).tolist(),
                                  deg_from_therapy_axis=round(angle_from_axis(p, T, axis), 1))
    print("band ..."); band_pts = build_band(T, axis, R2, balls)
    print("ti ..."); ti_holes = build_ti(T, axis, [f[0] for f in fus])
    print("cap ...")
    hyb_holes = build_hybrid([h[0] for h in ti_holes])
    eeg_holes = [dir_point(u) for nm, u in eeg_positions().items() if nm not in HYBRID_SITES]
    rebuild_cap(eeg_holes, ti_holes + hyb_holes, fus)
    print("v4 electronics ..."); build_v4_electronics(T, axis, R2, band_pts)
    print(f"built {len(PARTS)} parts in {time.time()-t0:.0f}s")
    A.INFO.update(under_shell_electrodes=[u[0] for u in under])
    V4.update(fusi_f0_MHz=FUSI_F0_MHZ, fusi_elements=f"{FUSI_N_ROW}+{FUSI_N_COL} RCA at {FUSI_F0_MHZ} MHz + {FUSI_HI_N}+{FUSI_HI_N} RCA at {FUSI_HI_F0_MHZ} MHz (stacked)",
              fusi_hi_f0_MHz=FUSI_HI_F0_MHZ, fusi_hi_pitch_mm=FUSI_HI_PITCH, fusi_aperture_mm=FUSI_AP,
              fusi_pitch_mm=FUSI_PITCH, n_ti=len(ti_holes), n_stim_pads_total=len(ti_holes) + len(HYBRID_SITES) + len(HYBRID_RIM))
    meta = dict(parts=[{k: v for k, v in p.items() if k != "shape"} for p in PARTS], steps=STEP_NAMES, electrodes=info,
                ablate={k: (v if not isinstance(v, np.ndarray) else v.tolist()) for k, v in A.INFO.items()},
                v4=V4,
                transducer=dict(focus=A.INFO["tumor"], axis=A.INFO["axis"],
                                face_center=list(np.array(A.INFO["tumor"]) + np.array(A.INFO["axis"]) * A.INFO["shell_R"])))
    return meta


if __name__ == "__main__":
    meta = main()
    with open(os.path.join(OUT, "parts_meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
