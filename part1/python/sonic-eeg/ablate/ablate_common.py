"""
SONIC-EEG Ablate: shared settings and helpers for every A-series script.

All Ablate scripts import this file. Change a design number HERE and every
simulation (and the CAD model, which uses the same numbers) stays in step.

Coordinates for ernie: 1 mm voxels from SimNIBS m2m_ernie/final_tissues.nii.gz,
loaded with the same canonical orientation as Day 6 (07_ernie_skull_focus.py):
axis 0 = left->right, axis 1 = back->front, axis 2 = bottom->top.
"""
from pathlib import Path
import importlib.util
import csv
import numpy as np

HERE = Path(__file__).resolve().parent
CODE = HERE.parent                       # sonic-eeg-code/
RES = HERE / "results"; RES.mkdir(exist_ok=True)
FIG = HERE / "figures"; FIG.mkdir(exist_ok=True)

# ===================== DESIGN (keep in sync with the CAD PARAMETERS) =====================
F0 = 500e3                 # Hz, therapy and imaging frequency
C_WATER = 1500.0
LAM = C_WATER / F0         # 3 mm
SHELL_R_MM = 120.0         # radius of the element faces (geometric focus at the shell centre)
SHELL_HALF_ANGLE = 75.0    # deg, how far the cap reaches down from its axis (v3.1; was 70)
EL_D_MM = 10.0             # element diameter (v3.1; was 9.0)
EL_PITCH_MM = 10.5         # centre-to-centre spacing on the shell
EEG_HOLE_R_MM = 12.0       # sleeve centre to element centre (v3.1: 12 mm sleeve + 1 mm gap + element radius; was 11)
MIN_WATER_GAP_MM = 8.0     # minimum water between element faces and scalp
KERF_FILL = 0.85

# ===================== HISTOTRIPSY / SAFETY NUMBERS =====================
P_INTRINSIC_MPA = 26.0     # intrinsic threshold (Michigan design value; 24.7-30.6 measured)
P_NANODROP_MPA = 10.8      # 50 % threshold with nanodroplets at 500 kHz (gel phantom)
P_TABI_MAX_MPA = 1.34      # MI 1.9 at 500 kHz, imaging mode cap
PULSE_CYCLES = 2
PRF_HZ = 200.0             # per-spot pulse rate in the plan (A08 sweeps the total rate)

# ===================== TUMOR (ernie) =====================
# Offset of the tumour centre from the centre of ernie's brain, in mm (right, front, up).
# Default: right fronto-parietal white matter, a common glioblastoma site.
TUMOR_OFFSET_MM = (28.0, 5.0, 25.0)
TUMOR_D_MM = 30.0
MARGIN_MM = 5.0

# SimNIBS conductivities (S/m) by ernie label, plus tumour and liquefied lesion
SIGMA = {0: 0.0, 1: 0.126, 2: 0.275, 3: 1.654, 4: 0.010, 5: 0.465, 6: 0.5, 7: 0.008, 8: 0.025,
         9: 0.6, 10: 0.16}
SIGMA_TUMOR = 0.35         # assumption; enhancing glioblastoma is roughly 0.3-0.5 S/m
SIGMA_LESION = 1.0         # assumption; liquefied lysate, sweep 0.5-1.5 in A06

# ---------------------------------------------------------------------------------------
_day6 = None
def day6():
    """Import the Day 6 module (ernie loader, tissue PROPS) without copying it."""
    global _day6
    if _day6 is None:
        s = importlib.util.spec_from_file_location("day6", CODE / "07_ernie_skull_focus.py")
        _day6 = importlib.util.module_from_spec(s); s.loader.exec_module(_day6)
    return _day6


def load_ernie(m2m="m2m_ernie"):
    """Labels (1 mm voxels) and the voxel->subject-mm affine of the canonical image."""
    import nibabel as nib
    img = nib.as_closest_canonical(nib.load(str(Path(m2m) / "final_tissues.nii.gz")))
    lab = np.asarray(img.dataobj).squeeze().astype(np.int16)
    return lab, img.affine


def nrm(v):
    v = np.asarray(v, float); return v / np.linalg.norm(v)


def head_geometry(lab):
    """Centre of the brain and of the head (voxel coords)."""
    brain = np.isin(lab, [1, 2])
    head = lab > 0
    return np.array(np.nonzero(brain)).mean(1), np.array(np.nonzero(head)).mean(1)


def tumor_center(lab):
    bc, _ = head_geometry(lab)
    t = bc + np.array(TUMOR_OFFSET_MM)
    lbl = lab[tuple(np.round(t).astype(int))]
    if lbl not in (1, 2):
        print(f"  WARNING: tumour centre lands on label {lbl}, not brain. Change TUMOR_OFFSET_MM.")
    return t


def add_tumor(lab, centre, d_mm=TUMOR_D_MM, label=20):
    """Return a copy of the labels with a spherical tumour (label 20) inside brain tissue."""
    g = np.indices(lab.shape).reshape(3, -1).T
    r = np.linalg.norm(g - centre, axis=1).reshape(lab.shape)
    out = lab.copy()
    out[(r <= d_mm / 2) & np.isin(lab, [1, 2, 3])] = label
    return out


def fib_dirs(n):
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n); th = np.pi * (1 + 5 ** 0.5) * i
    return np.c_[np.sin(phi) * np.cos(th), np.sin(phi) * np.sin(th), np.cos(phi)]


def eeg_directions(m2m="m2m_ernie", centre=None, affine=None):
    """Unit vectors (voxel frame) from `centre` to each 10-10 electrode of ernie.
    Uses m2m_ernie/eeg_positions/EEG10-10_UI_Jurak_2007.csv if it exists; else None."""
    f = Path(m2m) / "eeg_positions" / "EEG10-10_UI_Jurak_2007.csv"
    if not f.exists() or centre is None or affine is None:
        return None
    inv = np.linalg.inv(affine)
    dirs = []
    for row in csv.reader(open(f)):
        if not row or row[0].strip().lower() not in ("electrode", "fiducial"):
            continue
        if row[0].strip().lower() == "fiducial":
            continue
        xyz = np.array(list(map(float, row[1:4])))
        v = inv @ np.r_[xyz, 1.0]
        dirs.append(nrm(v[:3] - centre))
    return np.array(dirs) if dirs else None


def shell_layout(axis, eeg_dirs=None, R=SHELL_R_MM, half_angle=SHELL_HALF_ANGLE,
                 pitch=EL_PITCH_MM, hole_r=EEG_HOLE_R_MM, eeg_spacing_mm=35.0):
    """Element centres on the spherical cap, in shell-local mm (focus at origin).
    Returns (positions Nx3 relative to the focus, unit normals pointing at the focus).
    EEG keep-out holes come from real electrode directions if given, else an even spread."""
    axis = nrm(axis)
    area = 2 * np.pi * R ** 2 * (1 - np.cos(np.deg2rad(half_angle)))
    n_el = int(area / (pitch ** 2 * np.sqrt(3) / 2))
    d = fib_dirs(int(n_el / ((1 - np.cos(np.deg2rad(half_angle))) / 2)) + 1)
    # rotate so +z -> axis
    zc = np.array([0, 0, 1.0]); v = np.cross(zc, axis); s = np.linalg.norm(v); c = zc @ axis
    if s < 1e-9:
        Rm = np.eye(3) if c > 0 else np.diag([1, -1, -1])
    else:
        vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
        Rm = np.eye(3) + vx + vx @ vx * ((1 - c) / s ** 2)
    d = d @ Rm.T
    d = d[d @ axis >= np.cos(np.deg2rad(half_angle))]
    pos = d * R
    if eeg_dirs is None:
        nh = max(1, int(round(area / eeg_spacing_mm ** 2)))
        e = fib_dirs(4 * nh) @ Rm.T
        eeg_dirs = e[e @ axis >= np.cos(np.deg2rad(half_angle))][:nh]
    holes = np.asarray(eeg_dirs) * R
    keep = np.ones(len(pos), bool)
    for h in holes:
        keep &= np.linalg.norm(pos - h, axis=1) > hole_r
    pos = pos[keep]
    return pos, -pos / np.linalg.norm(pos, axis=1)[:, None]


def rot_z_to(axis):
    """Rotation matrix taking +z to `axis`."""
    axis = nrm(axis); zc = np.array([0, 0, 1.0]); v = np.cross(zc, axis); s = np.linalg.norm(v); c = zc @ axis
    if s < 1e-9:
        return np.eye(3) if c > 0 else np.diag([1.0, -1, -1])
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx * ((1 - c) / s ** 2)


def load_cad_layout(axis=(0, 0, 1.0)):
    """Element layout exported by the CAD model (cad_element_layout.csv, canonical frame with the
    helmet axis = +z, focus at the origin), rotated onto `axis`. None if the file is missing."""
    f = HERE / "cad_element_layout.csv"
    if not f.exists():
        return None
    a = np.loadtxt(f, delimiter=",", skiprows=1)
    Rm = rot_z_to(axis)
    return a[:, 1:4] @ Rm.T, a[:, 4:7] @ Rm.T


def rayleigh_field(el_pos_mm, el_d_mm, target_mm, obs_mm, f0=F0, c=C_WATER, sub=4):
    """Water-only Rayleigh integral from flat circular elements (each split into sub x sub
    patches), phased to focus on target. Unit surface pressure. Returns complex p at obs."""
    k = 2 * np.pi * f0 / c
    pos = np.asarray(el_pos_mm) * 1e-3
    nrm_ = -pos / np.linalg.norm(pos, axis=1)[:, None]          # faces point at the shell centre
    r_el = el_d_mm / 2 * 1e-3
    g = (np.arange(sub) + 0.5) / sub * 2 - 1
    U, Vv = np.meshgrid(g, g); m = U ** 2 + Vv ** 2 <= 1
    U, Vv = U[m] * r_el, Vv[m] * r_el
    dA = np.pi * r_el ** 2 / len(U)       # v3.1: a disc is all active area, so no KERF_FILL here
    pts = []
    for p, n in zip(pos, nrm_):
        a = nrm(np.cross(n, [0.3, 0.5, 0.8])); b = np.cross(n, a)
        pts.append(p + U[:, None] * a + Vv[:, None] * b)
    pts = np.concatenate(pts)
    tgt = np.asarray(target_mm) * 1e-3
    # v3.1 fix: ONE phase per element (from its centre). Phasing every sub-patch separately made each
    # element perfectly steerable, which hid the ~25% gain loss 20 mm off-centre.
    phase = np.repeat(np.exp(1j * k * np.linalg.norm(pos - tgt, axis=1)), len(U))
    obs = np.atleast_2d(obs_mm) * 1e-3
    out = np.empty(len(obs), complex)
    for i in range(0, len(obs), 32):
        r = np.linalg.norm(pts[None] - obs[i:i + 32, None], axis=2)
        out[i:i + 32] = (1j * k / (2 * np.pi)) * (np.exp(-1j * k * r) / r * phase[None]).sum(1) * dA
    return out


def mask_coords_in_order(mask, order="F"):
    """Voxel coords of a binary k-Wave mask in the order k-Wave lists them (MATLAB: column-major)."""
    idx = np.flatnonzero(mask.ravel(order=order))
    return np.array(np.unravel_index(idx, mask.shape, order=order)).T


def kw_medium(g, water=False, bona=None, extra=None):
    """k-Wave medium from labels using Day 6 PROPS; label 20 (tumour) and 21 (lesion) -> brain."""
    from kwave.kmedium import kWaveMedium
    props = dict(day6().PROPS)
    props[20] = props[2]; props[21] = (1520, 1020, 0.1)
    if extra:
        props.update(extra)
    if water:
        kw = dict(sound_speed=1500, density=1000, alpha_coeff=0.0022, alpha_power=1.5)
    else:
        c = np.zeros(g.shape, np.float32); rho = np.zeros(g.shape, np.float32); al = np.zeros(g.shape, np.float32)
        for k_, (ck, rk, ak) in props.items():
            m = g == k_
            c[m], rho[m], al[m] = ck, rk, ak
        kw = dict(sound_speed=c, density=rho, alpha_coeff=al, alpha_power=1.5)
    if bona is not None:
        kw["BonA"] = bona
    return kWaveMedium(**kw)


def write_csv(path, rows):
    keys = list(rows[0].keys())
    for r in rows[1:]:
        keys += [k for k in r if k not in keys]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in keys})


# ===================== 2D helpers (A03, A04, A05) =====================
def plane_basis(axis, plane="coronal"):
    """Two in-plane unit vectors (voxel frame). e1 = in-plane direction closest to the helmet axis."""
    n = {"coronal": np.array([0, 1.0, 0]), "axial": np.array([0, 0, 1.0]), "sagittal": np.array([1.0, 0, 0])}[plane]
    e1 = np.asarray(axis, float) - (np.asarray(axis) @ n) * n
    if np.linalg.norm(e1) < 1e-6:
        e1 = np.cross(n, [1.0, 0, 0]) if abs(n[0]) < 0.9 else np.cross(n, [0, 1.0, 0])
    e1 = nrm(e1); e2 = np.cross(n, e1)
    return e1, e2


def cut_plane(lab, centre, e1, e2, n, dx_mm):
    """n x n label grid at dx_mm, centred on `centre` (voxel coords). Row axis = e1, column axis = e2."""
    from scipy import ndimage
    off = (np.arange(n) - n / 2 + 0.5) * dx_mm
    P = (np.asarray(centre)[:, None, None] + e1[:, None, None] * off[None, :, None]
         + e2[:, None, None] * off[None, None, :])
    return ndimage.map_coordinates(lab, P.reshape(3, -1), order=0, mode="constant", cval=0).reshape(n, n), off


def arc_mask(g, dx_mm, R=SHELL_R_MM, half_angle=SHELL_HALF_ANGLE, hole_every_mm=35.0, hole_w_mm=2 * EEG_HOLE_R_MM):
    """The helmet's cut through a 2D slice: an arc of radius R around the grid centre, opening
    toward -row (the helmet axis points to row index 0), with EEG gaps. Returns mask, n_in_head."""
    n = g.shape[0]
    off = (np.arange(n) - n / 2 + 0.5) * dx_mm
    X, Y = np.meshgrid(off, off, indexing="ij")
    r = np.hypot(X, Y)
    ang = np.degrees(np.arctan2(Y, -X))                      # 0 deg = straight along -row
    ring = np.abs(r - R) <= dx_mm * 0.5
    arc = ring & (np.abs(ang) <= half_angle)
    s = R * np.deg2rad(ang)                                  # arc length from the axis
    if hole_every_mm:
        ph = (s + hole_every_mm / 2) % hole_every_mm - hole_every_mm / 2
        arc &= np.abs(ph) > hole_w_mm / 2
    in_head = (arc & (g > 0)).sum()
    return arc & (g == 0), in_head


_ORDER = {}
def sensor_order_2d(backend="python"):
    """Find whether k-Wave (this install, 2D) lists sensor-mask points in F or C order, by
    timing a pulse at two sensors at different distances. Cached."""
    if backend in _ORDER:
        return _ORDER[backend]
    from kwave.kgrid import kWaveGrid
    from kwave.ksource import kSource
    from kwave.ksensor import kSensor
    from kwave.kspaceFirstOrder import kspaceFirstOrder
    from kwave.kmedium import kWaveMedium
    n, dx = 64, 0.5e-3
    kg = kWaveGrid([n, n], [dx, dx]); dt = 0.3 * dx / 1500; Nt = 300; kg.setTime(Nt, dt)
    src = kSource(); m = np.zeros((n, n), bool); m[32, 32] = True; src.p_mask = m
    t = np.arange(Nt) * dt; src.p = (np.exp(-((t - 4e-6) / 1e-6) ** 2))[None, :]
    sm = np.zeros((n, n), bool); sm[32, 40] = True; sm[50, 32] = True   # C order: (32,40) first; F order: (50,32) first? (col 32 < col 40)
    out = np.asarray(kspaceFirstOrder(kg, kWaveMedium(sound_speed=1500, density=1000), src,
                                      kSensor(mask=sm, record=["p"]), pml_size=10, quiet=True, backend=backend)["p"])
    if out.shape[0] != 2:
        out = out.T
    first_arrives_first = np.argmax(np.abs(out[0])) < np.argmax(np.abs(out[1]))
    # (32,40) is 4 mm away, (50,32) is 9 mm away. In C order (32,40) is listed first; in F order (50,32) is.
    _ORDER[backend] = "C" if first_arrives_first else "F"
    return _ORDER[backend]


def helmet_layout(axis, eeg_dirs=None):
    """The helmet's element centres (focus at origin): the CAD export if present, else generated."""
    lay = load_cad_layout(axis)
    if lay is not None:
        return lay
    return shell_layout(axis, eeg_dirs)
