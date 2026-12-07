"""Clean offscreen renderer (pyrender / EGL): crease-angle smooth shading, 3-point
studio lighting, 2x supersampling, soft gradient background."""
import os, numpy as np
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
import trimesh, pyrender
from PIL import Image

def tess(shape, tol=0.02, ang=0.12):
    v, t = shape.tessellate(tol, ang)
    v = np.array([(p.x, p.y, p.z) for p in v], float); t = np.array(t, int)
    return trimesh.Trimesh(v, t, process=False)

def look_at(eye, target, up=(0, 0, 1)):
    eye, target, up = map(lambda a: np.asarray(a, float), (eye, target, up))
    f = target - eye; f /= np.linalg.norm(f)
    r = np.cross(f, up); r /= np.linalg.norm(r); u = np.cross(r, f)
    m = np.eye(4); m[:3, 0] = r; m[:3, 1] = u; m[:3, 2] = -f; m[:3, 3] = eye
    return m

def crease(m, angle_deg=32):
    m = trimesh.Trimesh(m.vertices, m.faces, process=True)
    try:
        return trimesh.graph.smooth_shade(m, angle=np.radians(angle_deg))
    except Exception:
        return m

def gradient_bg(w, h, top=(250, 251, 253), bottom=(222, 226, 233)):
    t = np.linspace(0, 1, h)[:, None, None]
    return (np.array(top) * (1 - t) + np.array(bottom) * t).repeat(w, 1).astype(np.float32)

class Renderer:
    """materials: list of dicts or rgba tuples; kind in {'matte','metal','plastic','skin','glass'}"""
    def __init__(self, meshes, colors, w=1600, h=1200, ss=2, kinds=None, crease_deg=32, prepared=False):
        self.w, self.h, self.ss = w, h, ss
        self.scene = pyrender.Scene(bg_color=[0, 0, 0, 0], ambient_light=[0.22] * 3)
        self.nodes = []
        for i, (m, c) in enumerate(zip(meshes, colors)):
            k = kinds[i] if kinds else "plastic"
            mm = m if prepared else crease(m, crease_deg)
            metal, rough = dict(metal=(0.75, 0.35), plastic=(0.0, 0.45), matte=(0.0, 0.85),
                                skin=(0.0, 0.6), glass=(0.0, 0.2)).get(k, (0.0, 0.5))
            mat = pyrender.MetallicRoughnessMaterial(baseColorFactor=list(c), metallicFactor=metal,
                                                     roughnessFactor=rough, doubleSided=True,
                                                     alphaMode="BLEND" if c[3] < 1 else "OPAQUE")
            self.nodes.append(self.scene.add(pyrender.Mesh.from_trimesh(mm, material=mat, smooth=True)))
        self.cam_node = self.scene.add(pyrender.PerspectiveCamera(yfov=np.radians(28), znear=5, zfar=6000), pose=np.eye(4))
        self.L = [self.scene.add(pyrender.DirectionalLight(intensity=i), pose=np.eye(4)) for i in (3.2, 1.3, 2.2, 0.8)]
        self.r = pyrender.OffscreenRenderer(w * ss, h * ss)
        self.bg = gradient_bg(w * ss, h * ss)

    def render(self, eye, target, poses=None, visible=None):
        eye, target = np.asarray(eye, float), np.asarray(target, float)
        P = look_at(eye, target)
        self.scene.set_pose(self.cam_node, P)
        r, u, f = P[:3, 0], P[:3, 1], -P[:3, 2]
        d = np.linalg.norm(eye - target)
        rig = [(-0.6 * r + 0.8 * u - 0.4 * f), (0.9 * r - 0.2 * u - 0.3 * f), (0.2 * r + 0.6 * u + 1.0 * f), (0.0 * r - 1.0 * u)]
        for node, v in zip(self.L, rig):
            pos = target - f * 0 + v / np.linalg.norm(v) * d
            self.scene.set_pose(node, look_at(pos, target))
        for i, n in enumerate(self.nodes):
            if poses is not None: self.scene.set_pose(n, poses[i])
            n.mesh.is_visible = True if visible is None else bool(visible[i])
        col, dep = self.r.render(self.scene, flags=pyrender.RenderFlags.RGBA)
        if col.shape[-1] == 4:
            a = col[..., 3:4].astype(np.float32) / 255.0
        else:   # some software renderers (OSMesa) return RGB only: use depth as the coverage mask
            a = (dep > 0)[..., None].astype(np.float32)
        img = col[..., :3].astype(np.float32) * a + self.bg * (1 - a)
        im = Image.fromarray(img.clip(0, 255).astype(np.uint8))
        if self.ss > 1: im = im.resize((self.w, self.h), Image.LANCZOS)
        return np.asarray(im)
