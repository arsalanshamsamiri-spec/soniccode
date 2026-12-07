"""
Anatomical head for the SONIC-EEG model (public templates only, no subject data)
  scalp  : MNE fsaverage head surface (outer skin, with face and ears), Loop-subdivided
  brain  : fsaverage5 pial surfaces (nilearn) + cerebellum/brainstem from MNI152 GM/WM
  CSF / skull : built as 3 mm / 7 mm layers around the brain, kept >= 4 mm inside the scalp
Writes head_v2.npz with closed meshes and a smoothed signed-distance field to the scalp.
Coordinates: fsaverage MRI (surface RAS) mm ~ MNI305:  +x right, +y nose, +z up.
"""
import os, numpy as np, trimesh, nibabel as nib, nilearn, mne
from scipy import ndimage
from skimage import measure
import manifold3d as mf

CSF_T, SKULL_T, SCALP_MIN = 3.0, 7.0, 4.0
NECK_Z = -125.0
MD = os.path.join(os.path.dirname(mne.__file__), "data", "fsaverage")
ND = os.path.join(os.path.dirname(nilearn.__file__), "datasets", "data")

# ---------- scalp ----------
s = mne.read_bem_surfaces(os.path.join(MD, "fsaverage-head.fif"), verbose=False)[0]
v, f = trimesh.remesh.subdivide_loop(s["rr"] * 1000.0, s["tris"], iterations=2)
scalp = trimesh.Trimesh(v, f, process=True)
trimesh.smoothing.filter_taubin(scalp, iterations=12)
scalp = scalp.slice_plane([0, 0, NECK_Z], [0, 0, 1], cap=True)
scalp.fix_normals()
print("scalp", len(scalp.faces), scalp.is_watertight, scalp.bounds.round(0).tolist())

# ---------- brain ----------
def gii(name):
    g = nib.load(os.path.join(ND, "fsaverage5", name))
    m = trimesh.Trimesh(g.darrays[0].data.astype(float), g.darrays[1].data, process=True)
    v, f = trimesh.remesh.subdivide_loop(m.vertices, m.faces, iterations=1)
    m = trimesh.Trimesh(v, f, process=True); trimesh.smoothing.filter_taubin(m, iterations=4); m.fix_normals()
    return m
pial_l, pial_r = gii("pial_left.gii.gz"), gii("pial_right.gii.gz")

# grid
lo = np.floor(scalp.bounds[0]) - 70; hi = np.ceil(scalp.bounds[1]) + 70
lo[2] = np.floor(scalp.bounds[0][2]) - 10
ax = [np.arange(lo[i], hi[i] + 1, 1.0) for i in range(3)]
shape = tuple(len(a) for a in ax)
def vox(m):
    """inside mask of a closed mesh on the grid (slice-wise winding via ray parity)"""
    vg = m.voxelized(pitch=1.0).fill()
    idx = np.round((vg.points - lo)).astype(int)
    M = np.zeros(shape, bool)
    ok = np.all((idx >= 0) & (idx < np.array(shape)), 1)
    M[tuple(idx[ok].T)] = True
    return M
head = vox(scalp)
brain = vox(pial_l) | vox(pial_r)
# cerebellum + stem from MNI152 GM/WM probability maps
gm = nib.load(os.path.join(ND, "mni_icbm152_gm_tal_nlin_sym_09a_converted.nii.gz"))
wm = nib.load(os.path.join(ND, "mni_icbm152_wm_tal_nlin_sym_09a_converted.nii.gz"))
prob = gm.get_fdata() + wm.get_fdata(); A = gm.affine
G = np.stack(np.meshgrid(*ax, indexing="ij"), -1)
ijk = np.round((G - A[:3, 3]) / np.diag(A)[:3]).astype(int)
ok = np.all((ijk >= 0) & (ijk < np.array(prob.shape)), -1)
P = np.zeros(shape, np.float32); P[ok] = prob[tuple(ijk[ok].T)]
X, Y, Z = G[..., 0], G[..., 1], G[..., 2]
cortex_zone = ndimage.binary_dilation(brain, iterations=3)
cb = (ndimage.gaussian_filter(P, 1.0) > 0.4) & ~cortex_zone & (
     ((Y < -38) & (Z < -16)) |                                        # cerebellum
     ((np.abs(X) < 13) & (Y > -42) & (Y < -8) & (Z < -16)))          # brainstem
cb[:, :, ax[2] < -72] = False
cb = ndimage.binary_opening(cb, iterations=4)
lab, n = ndimage.label(cb); cb = lab == (np.argmax(np.bincount(lab.ravel())[1:]) + 1)
brain_all = ndimage.binary_closing(brain | cb, iterations=2)
brain_all = ndimage.binary_fill_holes(brain_all)

d_in = ndimage.distance_transform_edt(head)
# smooth inner-skull shape: signed distance to the brain, low-pass filtered (6 mm),
# so the skull and CSF are smooth domes instead of copying every gyrus
sdb = ndimage.distance_transform_edt(~brain_all) - ndimage.distance_transform_edt(brain_all)
d_out_b = ndimage.gaussian_filter(sdb.astype(np.float32), 11.0)
d_true = ndimage.distance_transform_edt(~brain_all)
csf_o = ((d_out_b <= CSF_T + 3.5) | (d_true <= 1.0)) & (d_in > SCALP_MIN + SKULL_T * 0.4)
skl_o = ((d_out_b <= CSF_T + 3.5 + SKULL_T) | (d_true <= CSF_T + 3)) & (d_in > SCALP_MIN)
skl_o |= csf_o
for msk in (csf_o, skl_o): msk[:, :, ax[2] < -78] = False

def mc(mask, sigma=1.0, faces=None, smooth=10):
    fld = ndimage.gaussian_filter(mask.astype(np.float32), sigma)
    v, f, _, _ = measure.marching_cubes(fld, 0.5)
    m = trimesh.Trimesh(v + lo, f[:, ::-1], process=True)
    trimesh.smoothing.filter_taubin(m, iterations=smooth)
    if faces and len(m.faces) > faces: m = m.simplify_quadric_decimation(face_count=faces)
    m.fix_normals(); return m
skull_outer = mc(skl_o, 3.0, 40000, smooth=40)
csf_outer = mc(csf_o, 2.0, 40000, smooth=30)
brain_hull = mc(brain_all, 1.0, 40000)
cereb = mc(cb, 1.6, 20000, smooth=20)

def to_mf(m): return mf.Manifold(mf.Mesh(vert_properties=np.asarray(m.vertices, np.float32), tri_verts=np.asarray(m.faces, np.uint32)))
def from_mf(M):
    me = M.to_mesh(); return trimesh.Trimesh(me.vert_properties[:, :3], me.tri_verts, process=True)
def shell(outer, inner):
    try:
        r = from_mf(to_mf(outer) - to_mf(inner)); r.fix_normals(); return r
    except Exception as e:
        print("boolean failed", e); return outer
scalp_shell = shell(scalp, skull_outer)
skull_shell = shell(skull_outer, csf_outer)
csf_shell = shell(csf_outer, brain_hull)  # CSF fills the sulci down to the folded brain
for k, m in dict(scalp=scalp_shell, skull=skull_shell, csf=csf_shell, pial_l=pial_l, pial_r=pial_r, cereb=cereb).items():
    print(k, len(m.faces), "watertight", m.is_watertight)

# signed distance to scalp (+ outside), smoothed, for fitting the device
sdf = ndimage.distance_transform_edt(~head) - ndimage.distance_transform_edt(head)
sdf = ndimage.gaussian_filter(sdf.astype(np.float32), 1.5)
out = dict(sdf=sdf, lo=lo, scalp_outer_v=scalp.vertices, scalp_outer_f=scalp.faces)
for k, m in dict(scalp=scalp_shell, skull=skull_shell, csf=csf_shell, pial_l=pial_l, pial_r=pial_r, cereb=cereb).items():
    out[k + "_v"] = m.vertices.astype(np.float32); out[k + "_f"] = m.faces.astype(np.int32)
fid = mne.io.read_fiducials(os.path.join(MD, "fsaverage-fiducials.fif"))[0]
out["fid"] = np.array([d["r"] for d in fid]) * 1000.0     # LPA, Nasion, RPA
np.savez_compressed("head_v2.npz", **out)
print("saved")
