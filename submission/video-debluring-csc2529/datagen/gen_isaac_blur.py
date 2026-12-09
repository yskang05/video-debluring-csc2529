"""Unseen-scene motion-blur test set: replay LIBERO test camera trajectories inside an Isaac Sim scene.

For each chosen LIBERO test clip we take its camera trajectory (the 9 sub-exposure poses + mid pose stored in
data/libero_blur_v*/test/kinematics/<clip>.npz), move it rigidly into the Isaac scene (yaw + translation, the
LIBERO table top mapped onto the kitchen counter), attach a Franka hand at the robosuite eye_in_hand offset,
and render every physics substep of every exposure window with the RTX renderer. Blur = linear-space mean of
those renders, exactly as in gen_libero_blur.py. Motion, timing, shake and kinematics are therefore identical to
the LIBERO clip; only the scene / renderer changes.

    conda activate isaac
    OMNI_KIT_ACCEPT_EULA=YES python datagen/gen_isaac_blur.py --version v1 --n_clips 20
    OMNI_KIT_ACCEPT_EULA=YES python datagen/gen_isaac_blur.py --version v2 --n_clips 20

Output: data/isaac_<scene>_v{1,2}/test/{gt,blur,depth,depth_blur,kinematics}/ + meta_info_test.txt (same layout
and npz keys as data/libero_blur_v*). Extra npz keys: kitchen_from_libero (4x4), src_clip, scene.
v2 uses the v2 (shaken) camera poses; the hand follows the unshaken v1 poses, as in LIBERO v2.
"""
import argparse
import glob
import json
import math
import os
import os.path as osp
import time

import cv2
import h5py
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

REPO = osp.dirname(osp.dirname(osp.abspath(__file__)))
N_KIN = 9
CV2GL = np.diag([1.0, -1.0, -1.0, 1.0])  # OpenCV camera axes <-> USD/OpenGL camera axes
# robosuite panda: eye_in_hand camera in the right_hand frame (pos 0.05 0 0, quat wxyz 0 .707 .707 0); right_hand
# is the flange rotated -45 deg about z, i.e. the same frame as Isaac's panda_hand.
HAND_FROM_CAM = np.eye(4)
HAND_FROM_CAM[:3, :3] = [[0, 1, 0], [1, 0, 0], [0, 0, -1]]
HAND_FROM_CAM[:3, 3] = [0.05, 0, 0]
FINGERTIP = np.array([0, 0, 0.1034, 1.0])  # panda_hand frame
FRANKA_USD = "/Isaac/Robots/FrankaRobotics/FrankaPanda/franka.usd"

# Per-scene placement: counter-top height, regions where the look-at centroid may land, and keep-out boxes
# (camera centre and fingertips must stay outside them, with a margin). Numbers from the scene's prim bounds.
SCENES = {
    "kitchen_with_orange": dict(
        usd="data/isaac_scenes/kitchen_with_orange/scene.usd",
        top_z=0.92,
        anchors=[(0.45, 2.70, -0.45, -0.20), (2.80, 3.50, -0.45, -0.20), (3.60, 4.20, -0.45, -0.20)],  # x0 x1 y0 y1
        yaw_deg=90.0,  # LIBERO +x (robot base -> table) maps to kitchen +y (room -> wall)
        boxes=[  # (min xyz, max xyz)
            ((-1, -0.02, -1), (6, 1, 4)),  # back wall
            ((-1, -4, -1), (0.02, 1, 4)),  # left wall
            ((5.52, -4, -1), (7, 1, 4)),  # right wall
            ((0.25, -0.65, -1), (4.25, 0.0, 0.92)),  # counter / stove / dishwasher body
            ((4.25, -0.80, -1), (5.2, 0.0, 4)),  # fridge
            ((0.25, -0.44, 1.69), (4.25, 0.0, 4)),  # wall cabinets / microwave
            ((0.53, -0.49, 0.9), (0.66, -0.07, 1.23)),  # coffee machine
            ((3.70, -0.40, 0.9), (3.88, -0.10, 1.08)),  # toaster
            ((1.15, -0.12, 0.9), (1.35, -0.02, 1.25)),  # faucet
        ],
        dome=1000.0,
    ),
    "lightwheel_toyroom": dict(  # kids' table with toy blocks; table has a ~9 cm raised rim
        usd="data/isaac_scenes/lightwheel_toyroom/scene.usd",
        top_z=0.455,
        anchors=[(-0.85, 0.08, -0.20, 0.20)],
        yaw_deg=90.0,
        boxes=[
            ((-0.98, -0.36, -1), (0.21, 0.36, 0.455)),  # table body
            ((-0.98, -0.36, -1), (-0.93, 0.36, 0.55)),  # rim (4 sides)
            ((0.16, -0.36, -1), (0.21, 0.36, 0.55)),
            ((-0.98, -0.36, -1), (0.21, -0.31, 0.55)),
            ((-0.98, 0.31, -1), (0.21, 0.36, 0.55)),
            ((-1.41, -0.30, -1), (-0.96, 0.15, 0.61)),  # chairs
            ((0.34, -0.29, -1), (0.79, 0.15, 0.61)),
            ((-5, -6, -1), (5, 6, 0.01)),  # floor
            ((-5, -6, 2.5), (5, 6, 4)),  # roof
        ],
        dome=0.0,  # scene has its own dome + rect light
    ),
    "lightwheel_bedroom": dict(  # low white marble table with a shirt, by the window
        usd="data/isaac_scenes/lightwheel_bedroom/scene.usd",
        top_z=3.28,
        anchors=[(-1.20, -0.65, 8.40, 8.80)],  # around the shirt (bare marble elsewhere)
        yaw_deg=90.0,
        boxes=[
            ((-1.43, 8.23, -1), (-0.33, 9.23, 3.28)),  # table
            ((-1.22, 8.42, 3.28), (-0.62, 8.76, 3.33)),  # shirt
            ((-0.85, 9.24, 3.17), (-0.15, 9.41, 6)),  # curtain
            ((-5, 9.40, -1), (1, 11, 6)),  # window wall
            ((0.09, 3, -1), (1, 11, 6)),  # right wall
            ((-5, 3, -1), (1, 11, 2.77)),  # floor
            ((-5, 3, 5.40), (1, 11, 7)),  # ceiling / spotlights
        ],
        dome=0.0,  # scene has its own lights
    ),
}


# ----------------------------------------------------------------------------- helpers (same as gen_libero_blur.py)
def srgb_to_linear(x):
    x = x.astype(np.float32) / 255.0
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(x):
    x = np.clip(x, 0.0, 1.0)
    y = np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - 0.055)
    return np.clip(np.round(y * 255.0), 0, 255).astype(np.uint8)


def pose_inv(T):
    Ti = np.eye(4)
    Ti[:3, :3] = T[:3, :3].T
    Ti[:3, 3] = -T[:3, :3].T @ T[:3, 3]
    return Ti


def blur_extent_px(depth, K, poses_wc, mid_wc, grid=24):
    H, W = depth.shape
    ys, xs = np.meshgrid(np.linspace(0, H - 1, grid), np.linspace(0, W - 1, grid), indexing="ij")
    ys, xs = ys.round().astype(int).ravel(), xs.round().astype(int).ravel()
    z = depth[ys, xs]
    pc = (np.linalg.inv(K) @ np.stack([xs, ys, np.ones_like(xs)], 0).astype(np.float64)) * z
    out = {}
    for mode in ("full", "rot", "trans"):
        uv = []
        for Tw in poses_wc:
            Trel = pose_inv(Tw) @ mid_wc
            Rr, tr = Trel[:3, :3], Trel[:3, 3]
            if mode == "rot":
                tr = np.zeros(3)
            if mode == "trans":
                Rr = np.eye(3)
            q = K @ (Rr @ pc + tr[:, None])
            uv.append(q[:2] / np.clip(q[2:], 1e-6, None))
        seg = np.linalg.norm(np.diff(np.stack(uv, 0), axis=0), axis=1).sum(0)
        out[mode] = float(seg.mean())
        if mode == "full":
            out["full_p95"] = float(np.percentile(seg, 95))
    return out


def yaw_trans(yaw, t):
    A = np.eye(4)
    c, s = math.cos(yaw), math.sin(yaw)
    A[:3, :3] = [[c, -s, 0], [s, c, 0], [0, 0, 1]]
    A[:3, 3] = t
    return A


# ----------------------------------------------------------------------------- LIBERO source clip
def load_source(clip, version):
    """Camera poses (v1 or v2), unshaken poses for the hand (always v1), LIBERO table height, finger openings."""
    k1 = dict(np.load(osp.join(REPO, f"data/libero_blur_v1/test/kinematics/{clip}.npz")))
    kc = k1 if version == "v1" else dict(np.load(osp.join(REPO, f"data/libero_blur_{version}/test/kinematics/{clip}.npz")))
    speedup = float(kc["speedup"])
    E = max(1, int(round(float(kc["exposure_s"]) * speedup / 0.002)))  # LIBERO physics dt = 2 ms (teleop time)
    # table height: mode of world z over the upper image rows of a few GT depth maps
    K = kc["K"].astype(np.float64)
    zs = []
    for t in range(0, len(kc["mid_pose"]), max(1, len(kc["mid_pose"]) // 8)):
        d = cv2.imread(osp.join(REPO, f"data/libero_blur_v1/test/depth/{clip}/{t:08d}.png"), -1) / 1000.0
        ys, xs = np.mgrid[0:176:4, 0:256:4]
        z = d[ys, xs]
        p = np.stack([(xs - K[0, 2]) / K[0, 0] * z, (ys - K[1, 2]) / K[1, 1] * z, z, np.ones_like(z)], -1).reshape(-1, 4)
        zs.append((p @ k1["mid_pose"][t].astype(np.float64).T)[:, 2])
    h, e = np.histogram(np.concatenate(zs), bins=np.arange(0.0, 1.5, 0.005))
    table_z = float(e[h.argmax()] + 0.0025)
    # finger openings at each frame's mid-exposure demo step
    suite, task, demo = clip.split("__")
    with h5py.File(osp.join(REPO, f"data/libero_slim/{suite}/{task}_demo.hdf5"), "r") as f:
        st = f[f"data/{demo}/states"][:]
    F = int(round(speedup * 25))
    steps = np.clip([((k + 1) * F) // 25 for k in range(len(kc["mid_pose"]))], 0, len(st) - 1)
    fingers = np.stack([st[steps, 8], -st[steps, 9]], 1).clip(0, 0.04)
    k2_mid = np.load(osp.join(REPO, f"data/libero_blur_v2/test/kinematics/{clip}.npz"))["mid_pose"]  # for the v1/v2-shared clearance check
    return dict(kc=kc, k1=k1, k2_mid=k2_mid, E=E, table_z=table_z, fingers=fingers)


def sub_poses(exp_poses, mid_pose, E):
    """Interpolate the stored 9 sub-exposure poses (+ mid) to all E substeps of the exposure."""
    idx = np.linspace(0, E - 1, N_KIN).round()
    keys = {float(i): P for i, P in zip(idx, exp_poses)}
    keys[float(E // 2)] = mid_pose
    ts = np.array(sorted(keys))
    Ps = np.stack([keys[t] for t in ts]).astype(np.float64)
    g = np.arange(E, dtype=np.float64)
    out = np.tile(np.eye(4), (E, 1, 1))
    if len(ts) == 1:
        out[:] = Ps[0]
        return out
    out[:, :3, :3] = Slerp(ts, Rotation.from_matrix(Ps[:, :3, :3]))(g).as_matrix()
    for a in range(3):
        out[:, a, 3] = np.interp(g, ts, Ps[:, a, 3])
    return out


# ----------------------------------------------------------------------------- placement
def look_points(poses, top_z):
    """Where each camera's optical axis hits the plane z = top_z (OpenCV axes: +z forward)."""
    o, d = poses[:, :3, 3], poses[:, :3, 2]
    s = (top_z - o[:, 2]) / np.where(np.abs(d[:, 2]) < 1e-3, -1e-3, d[:, 2])
    s = np.clip(s, 0.05, 1.0)
    return o + d * s[:, None]


def place(src, scene, rng, tries=400, margin=0.02):
    """Random yaw/translation mapping LIBERO -> scene that keeps camera and fingertips out of the keep-out boxes."""
    P_cam = np.concatenate([src["kc"]["exp_poses"], src["kc"]["mid_pose"][:, None]], 1).reshape(-1, 4, 4).astype(np.float64)
    P_hand = np.concatenate([src["k1"]["exp_poses"], src["k1"]["mid_pose"][:, None]], 1).reshape(-1, 4, 4).astype(np.float64)
    tips = (P_hand @ CV2GL @ pose_inv(HAND_FROM_CAM) @ FINGERTIP)[:, :3]
    cam = P_cam[:, :3, 3]
    lp = look_points(src["kc"]["mid_pose"].astype(np.float64), src["table_z"])[:, :2].mean(0)
    # table top -> counter top, but never let a fingertip go below the counter (LIBERO grasps touch the table, and
    # the depth-based table estimate can latch onto a higher surface)
    dz = max(scene["top_z"] - src["table_z"], scene["top_z"] + 0.003 - tips[:, 2].min())
    lo = np.array([b[0] for b in scene["boxes"]])
    hi = np.array([b[1] for b in scene["boxes"]])
    for _ in range(tries):
        x0, x1, y0, y1 = scene["anchors"][rng.integers(len(scene["anchors"]))]
        anchor = np.array([rng.uniform(x0, x1), rng.uniform(y0, y1)])
        yaw = math.radians(scene["yaw_deg"] + rng.uniform(-25, 25))
        R2 = np.array([[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]])
        A = yaw_trans(yaw, np.r_[anchor - R2 @ lp, dz])
        hit = False
        for P, m in ((cam, margin), (tips, 0.0)):  # camera keeps a margin, fingertips may touch surfaces
            w = P @ A[:3, :3].T + A[:3, 3]
            hit |= bool(np.all((w[:, None] > lo[None] - m) & (w[:, None] < hi[None] + m), -1).any())
        if not hit:
            return A
    return None


# ----------------------------------------------------------------------------- Isaac renderer
class Renderer:
    def __init__(self, usd, res, ss, rt_subframes, dome, full_arm=False):
        from isaacsim import SimulationApp

        self.app = SimulationApp({"headless": True, "renderer": "RayTracedLighting", "anti_aliasing": 0})
        import carb
        import omni.replicator.core as rep
        import omni.usd
        from isaacsim.storage.native import get_assets_root_path
        from pxr import Gf, Usd, UsdGeom, UsdLux

        self.rep, self.Gf, self.UsdGeom = rep, Gf, UsdGeom
        st = carb.settings.get_settings()
        st.set("/rtx/post/motionblur/enabled", False)
        st.set("/omni/replicator/captureOnPlay", False)
        if usd:
            omni.usd.get_context().open_stage(usd)
        else:  # empty stage; the caller builds the scene (gen_isaac_stack_blur.py)
            omni.usd.get_context().new_stage()
        for _ in range(10):
            self.app.update()
        stage = self.stage = omni.usd.get_context().get_stage()
        if dome > 0:
            UsdLux.DomeLight.Define(stage, "/GenDomeLight").CreateIntensityAttr(dome)
        # Franka hand + fingers (+ arm links if full_arm); posed kinematically, physics never runs
        g = stage.DefinePrim("/Gripper", "Xform")
        g.GetReferences().AddReference(get_assets_root_path() + FRANKA_USD)
        for _ in range(10):
            self.app.update()
        keep = ["panda_hand", "panda_leftfinger", "panda_rightfinger"] + ([f"panda_link{i}" for i in range(8)] if full_arm else [])
        keep = [n for n in keep if stage.GetPrimAtPath(f"/Gripper/{n}").IsValid()]
        for p in g.GetChildren():
            if p.GetName() not in keep:
                p.SetActive(False)
        xc = UsdGeom.XformCache()
        M = {n: np.array(xc.GetLocalToWorldTransform(stage.GetPrimAtPath(f"/Gripper/{n}"))).T for n in keep}
        self.rest = M  # zero-joint link poses (for checking an external FK against the asset)
        self.finger_rel = {n: pose_inv(M["panda_hand"]) @ M[n] for n in ("panda_leftfinger", "panda_rightfinger")}
        self.ops = {}
        for n in M:
            xf = UsdGeom.Xformable(stage.GetPrimAtPath(f"/Gripper/{n}"))
            xf.ClearXformOpOrder()
            self.ops[n] = xf.AddTransformOp()
        # wrist camera: fovy 75 deg, square
        cam = UsdGeom.Camera.Define(stage, "/WristCam")
        ap = 20.955
        cam.CreateHorizontalApertureAttr(ap)
        cam.CreateVerticalApertureAttr(ap)
        cam.CreateFocalLengthAttr(ap / (2 * math.tan(math.radians(75 / 2))))
        cam.CreateClippingRangeAttr(Gf.Vec2f(0.005, 100.0))
        xf = UsdGeom.Xformable(cam.GetPrim())
        xf.ClearXformOpOrder()
        self.cam_op = xf.AddTransformOp()
        self.res, self.ss, self.rt = res, ss, rt_subframes
        rp = rep.create.render_product("/WristCam", (res * ss, res * ss))
        self.rgb = rep.AnnotatorRegistry.get_annotator("rgb")
        self.dep = rep.AnnotatorRegistry.get_annotator("distance_to_image_plane")
        self.rgb.attach(rp)
        self.dep.attach(rp)
        self.set_pose(np.eye(4) @ yaw_trans(0, [1, -1, 1.3]), np.eye(4), (0.04, 0.04))
        for _ in range(20):  # warm-up: shader compilation + light convergence
            rep.orchestrator.step(rt_subframes=8, delta_time=0.0, pause_timeline=True)

    def _set(self, op, T):
        op.Set(self.Gf.Matrix4d(T.T.tolist()))

    def set_pose(self, cam_cv, hand_cam_cv, fingers):
        """cam_cv / hand_cam_cv: camera->world in OpenCV axes (hand follows the unshaken camera)."""
        self._set(self.cam_op, cam_cv @ CV2GL)
        H = hand_cam_cv @ CV2GL @ pose_inv(HAND_FROM_CAM)
        self._set(self.ops["panda_hand"], H)
        for n, w in zip(("panda_leftfinger", "panda_rightfinger"), fingers):
            off = np.eye(4)
            off[1, 3] = w if n == "panda_leftfinger" else -w
            self._set(self.ops[n], H @ off @ self.finger_rel[n])

    def set_arm(self, link_poses):
        """link_poses: {"panda_link<i>": 4x4 world pose} (full_arm only)."""
        for n, T in link_poses.items():
            if n in self.ops:
                self._set(self.ops[n], T)

    def render(self):
        self.rep.orchestrator.step(rt_subframes=self.rt, delta_time=0.0, pause_timeline=True)
        rgb = np.asarray(self.rgb.get_data())[..., :3]
        dep = np.asarray(self.dep.get_data(), np.float32)
        dep = np.where(np.isfinite(dep), dep, 65.0)
        s, r = self.ss, self.res
        lin = srgb_to_linear(rgb).reshape(r, s, r, s, 3).mean((1, 3))  # supersampling AA in linear space
        return lin, dep.reshape(r, s, r, s).mean((1, 3))

    def close(self):
        self.app.close()


# ----------------------------------------------------------------------------- per clip
def clear_of_geometry(R, src, A, thresh=0.04, max_frac=0.005):
    """Depth-only pass over every mid-exposure pose of both v1 and v2 (so both versions get the same placement):
    reject if the camera is within `thresh` m of any surface over more than `max_frac` of the rows above the gripper.
    Catches geometry the keep-out boxes miss (e.g. the raised parts of a cloth)."""
    for mids in (src["k1"]["mid_pose"], src["k2_mid"]):
        for t in range(len(src["fingers"])):
            R.set_pose(A @ mids[t], A @ src["k1"]["mid_pose"][t], src["fingers"][t])
            _, d = R.render()
            if (d[:176] < thresh).mean() > max_frac:
                return False
    return True


def render_clip(R, src, A, max_sub):
    kc, k1, E = src["kc"], src["k1"], src["E"]
    T = len(kc["mid_pose"])
    sel = np.arange(E) if (max_sub is None or E <= max_sub) else np.unique(np.linspace(0, E - 1, max_sub).round().astype(int))
    if E // 2 not in sel:
        sel = np.unique(np.r_[sel, E // 2])
    gt, blur, depth, depth_blur, near_frac = [], [], [], [], []
    R.set_pose(A @ kc["exp_poses"][0, 0], A @ k1["exp_poses"][0, 0], src["fingers"][0])  # settle RTX history after the jump
    for _ in range(4):
        R.rep.orchestrator.step(rt_subframes=8, delta_time=0.0, pause_timeline=True)
    for t in range(T):
        Pc = A @ sub_poses(kc["exp_poses"][t], kc["mid_pose"][t], E)
        Ph = A @ sub_poses(k1["exp_poses"][t], k1["mid_pose"][t], E)
        acc, acc_d = 0.0, 0.0
        for g in sel:
            R.set_pose(Pc[g], Ph[g], src["fingers"][t])
            lin, d = R.render()
            acc, acc_d = acc + lin, acc_d + d
            if g == E // 2:
                gt.append(linear_to_srgb(lin))
                depth.append(d)
                near_frac.append(float((d[:176] < 0.04).mean()))
        blur.append(linear_to_srgb(acc / len(sel)))
        depth_blur.append((acc_d / len(sel)).astype(np.float32))
    return gt, blur, depth, depth_blur, near_frac, len(sel)


def save_clip(out_split, clip, gt, blur, depth, depth_blur, src, A, scene_name):
    kc = src["kc"]
    for sub in ("gt", "blur", "depth", "depth_blur"):
        os.makedirs(osp.join(out_split, sub, clip), exist_ok=True)
    os.makedirs(osp.join(out_split, "kinematics"), exist_ok=True)
    for t in range(len(gt)):
        name = f"{t:08d}.png"
        cv2.imwrite(osp.join(out_split, "gt", clip, name), gt[t][..., ::-1])
        cv2.imwrite(osp.join(out_split, "blur", clip, name), blur[t][..., ::-1])
        cv2.imwrite(osp.join(out_split, "depth", clip, name), np.clip(depth[t] * 1000, 0, 65535).round().astype(np.uint16))
        cv2.imwrite(osp.join(out_split, "depth_blur", clip, name), np.clip(depth_blur[t] * 1000, 0, 65535).round().astype(np.uint16))
    mids = np.einsum("ij,tjk->tik", A, kc["mid_pose"].astype(np.float64))
    exp = np.einsum("ij,tnjk->tnik", A, kc["exp_poses"].astype(np.float64))
    K = kc["K"].astype(np.float64)
    stats = [blur_extent_px(depth[t].astype(np.float64), K, exp[t], mids[t]) for t in range(len(gt))]
    out = {k: v for k, v in kc.items()}  # rel_twist, cam_vel, qpos, qvel, timing, shake: unchanged (frame-invariant)
    out.update(
        mid_pose=mids.astype(np.float32), exp_poses=exp.astype(np.float32),
        blur_px=np.array([s["full"] for s in stats], np.float32), blur_px_p95=np.array([s["full_p95"] for s in stats], np.float32),
        blur_px_rot=np.array([s["rot"] for s in stats], np.float32), blur_px_trans=np.array([s["trans"] for s in stats], np.float32),
        kitchen_from_libero=A.astype(np.float32), src_clip=np.array(src["clip"]), scene=np.array(scene_name),
    )
    np.savez_compressed(osp.join(out_split, "kinematics", f"{clip}.npz"), **out)
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", default="kitchen_with_orange", choices=list(SCENES))
    ap.add_argument("--version", default="v1", choices=["v1", "v2"])
    ap.add_argument("--out", default=None, help="default data/isaac_<scene>_<version>")
    ap.add_argument("--n_clips", type=int, default=20, help="evenly spaced over the sorted LIBERO test clips")
    ap.add_argument("--clips", nargs="*", default=None, help="explicit LIBERO test clip names (overrides --n_clips)")
    ap.add_argument("--res", type=int, default=256)
    ap.add_argument("--ss", type=int, default=2, help="supersampling factor per axis")
    ap.add_argument("--rt_subframes", type=int, default=2)
    ap.add_argument("--max_sub", type=int, default=None, help="cap renders per exposure (default: every substep)")
    ap.add_argument("--max_frames", type=int, default=None, help="debug: truncate clips")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--place_tries", type=int, default=30, help="placements tried before skipping a clip")
    args = ap.parse_args()

    scene = SCENES[args.scene]
    out = args.out or osp.join(REPO, f"data/isaac_{args.scene}_{args.version}")
    out_split = osp.join(out, "test")
    os.makedirs(out_split, exist_ok=True)
    all_clips = sorted(osp.basename(f)[:-4] for f in glob.glob(osp.join(REPO, "data/libero_blur_v1/test/kinematics/*.npz")))
    clips = args.clips or [all_clips[i] for i in np.linspace(0, len(all_clips) - 1, args.n_clips).round().astype(int)]

    logf = open(osp.join(out, "progress.log"), "a")  # Kit swallows stdout

    def log_line(d):
        logf.write(json.dumps(d) + "\n")
        logf.flush()

    R = Renderer(osp.join(REPO, scene["usd"]), args.res, args.ss, args.rt_subframes, scene["dome"])
    log_line(dict(started=clips, args=vars(args)))
    meta_lines, log = [], []
    for ci, clip in enumerate(clips):
        t0 = time.time()
        src = load_source(clip, args.version)
        src["clip"] = clip
        if args.max_frames:
            for key in ("kc", "k1"):
                src[key] = {k: (v[: args.max_frames] if getattr(v, "ndim", 0) >= 1 and len(v) == len(src["k1"]["mid_pose"]) and k != "exp_times" else v)
                            for k, v in src[key].items()}
            src["fingers"] = src["fingers"][: args.max_frames]
        if args.max_frames:
            src["k2_mid"] = src["k2_mid"][: args.max_frames]
        rng = np.random.default_rng([args.seed, ci])  # same placement for v1 and v2
        for attempt in range(args.place_tries):
            A = place(src, scene, rng)
            if A is None or clear_of_geometry(R, src, A):
                break
            log_line(dict(clip=clip, attempt=attempt, rejected="camera inside/too close to geometry"))
        else:
            A = None
        if A is None:
            log_line(dict(clip=clip, skipped="no collision-free placement"))
            continue
        gt, blur, depth, depth_blur, near, n_sub = render_clip(R, src, A, args.max_sub)
        name = f"{args.scene}__{clip}"
        stats = save_clip(out_split, name, gt, blur, depth, depth_blur, src, A, args.scene)
        meta_lines.append(f"{name} {len(gt)} ({args.res},{args.res},3) 00000000 1")
        rec = dict(clip=name, frames=len(gt), E=src["E"], renders_per_frame=n_sub, table_z=round(src["table_z"], 3),
                   near_frac_max=round(max(near), 4), blur_px_mean=round(float(np.mean([s["full"] for s in stats])), 2),
                   sec=round(time.time() - t0, 1))
        log.append(rec)
        log_line(rec)
        with open(osp.join(out, "meta_info_test.txt"), "w") as fo:  # rewritten each clip so partial runs are usable
            fo.write("\n".join(meta_lines) + "\n")
        with open(osp.join(out, "gen_log.jsonl"), "w") as fo:
            fo.write("\n".join(json.dumps(r) for r in log) + "\n")
    R.close()


if __name__ == "__main__":
    main()
