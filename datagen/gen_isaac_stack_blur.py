"""Unseen-scene AND unseen-motion test set: Isaac Lab Franka cube-stacking demos rendered with motion blur.

Source: the 10 human teleop demos of Isaac-Stack-Cube-Franka-IK-Rel-v0 (Isaac Lab Mimic, 20 Hz control),
    data/isaaclab_stack/dataset.hdf5  <-  .../Assets/Isaac/5.1/Isaac/IsaacLab/Mimic/franka_stack_datasets/dataset.hdf5
The scene is rebuilt as in Isaac Lab's stack env cfg (Seattle lab table, blue/red/green blocks, grid ground plane at
-1.05 m, grey dome light). The recorded joint states drive a Franka hand through forward kinematics (checked: 0.00 mm
against the recorded eef poses), the cubes follow their recorded poses, and the wrist camera uses the LIBERO
robosuite eye_in_hand mount, so the gripper looks the same as in training.

Time model = gen_libero_blur.py: each 50 ms control step is split into 25 substeps of 2 ms teleop time, the robot runs
`speedup` x faster (U[1,4] per clip), video at 20 fps, exposure = duty (U[0.5,1]) x frame interval, blur = linear-space
mean of one render per substep. States exist only every 20 Hz step, so substep poses come from a cubic spline of the
joint angles (cubes: linear + slerp). v2 adds the LIBERO camera-mount shake (0-5 deg, 2-12 Hz).

    conda activate isaac
    OMNI_KIT_ACCEPT_EULA=YES python datagen/gen_isaac_stack_blur.py --version v1
    OMNI_KIT_ACCEPT_EULA=YES python datagen/gen_isaac_stack_blur.py --version v2

Output: data/isaaclab_stack_v{1,2}/test/{gt,blur,depth,depth_blur,kinematics}/ + meta_info_test.txt (LIBERO layout).
"""
import argparse
import json
import math
import os
import os.path as osp
import time

import cv2
import h5py
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation, Slerp

from gen_isaac_blur import CV2GL, HAND_FROM_CAM, N_KIN, REPO, Renderer, blur_extent_px, linear_to_srgb, pose_inv

N_SUB = 25  # substeps per 20 Hz control step (LIBERO: 500 Hz physics)
SUB_DT_TELEOP = 0.002
K = np.array([[166.81285, 0, 128.0], [0, 166.81285, 128.0], [0, 0, 1]])  # LIBERO wrist camera, 256x256, fovy 75
# Franka Panda modified-DH (a_{i-1}, d_i, alpha_{i-1}); flange +0.107 z, hand rotated -45 deg about z
DH = [(0, 0.333, 0), (0, 0, -np.pi / 2), (0, 0.316, np.pi / 2), (0.0825, 0, np.pi / 2), (-0.0825, 0.384, -np.pi / 2),
      (0, 0, np.pi / 2), (0.088, 0, np.pi / 2)]


def _dh(a, d, al, q):
    ca, sa, cq, sq = np.cos(al), np.sin(al), np.cos(q), np.sin(q)
    return np.array([[cq, -sq, 0, a], [sq * ca, cq * ca, -sa, -d * sa], [sq * sa, cq * sa, ca, d * ca], [0, 0, 0, 1]])


def fk_links(q):
    """Poses (robot base frame) of panda_link0..7 and panda_hand from the 7 arm joint angles."""
    Ts = [np.eye(4)]
    for (a, d, al), qi in zip(DH, q):
        Ts.append(Ts[-1] @ _dh(a, d, al, qi))
    return Ts + [Ts[-1] @ _dh(0, 0.107, 0, 0) @ _dh(0, 0, 0, -np.pi / 4)]


def fk_hand(q):
    return fk_links(q)[-1]


def pose7(p):  # (x y z qw qx qy qz) -> 4x4
    T = np.eye(4)
    T[:3, :3] = Rotation.from_quat([p[4], p[5], p[6], p[3]]).as_matrix()
    T[:3, 3] = p[:3]
    return T


# same as gen_libero_blur.py (v2 camera-mount shake, rotation offset in camera axes)
def make_shake(rng, amp_deg_range, freq_range, n_sines=3):
    amp = np.radians(rng.uniform(*amp_deg_range))
    f = rng.uniform(*freq_range, size=(3, n_sines))
    ph = rng.uniform(0, 2 * np.pi, size=(3, n_sines))
    w = rng.uniform(0.3, 1.0, size=(3, n_sines))
    w = w / w.sum(1, keepdims=True) * amp
    return dict(amp_deg=float(np.degrees(amp)), f=f, ph=ph, w=w)


def shake_rotvec(sh, t):
    return (sh["w"] * np.sin(2 * np.pi * sh["f"] * t + sh["ph"])).sum(1)


class Demo:
    """Continuous-time (in control steps) robot + cube state of one demo."""

    def __init__(self, d):
        st = d["states"]
        J = st["articulation/robot/joint_position"][:].astype(np.float64)
        self.n = len(J)
        self.u = np.arange(self.n, dtype=np.float64)
        self.q = CubicSpline(self.u, J, axis=0)
        self.base = pose7(st["articulation/robot/root_pose"][0])
        self.cubes = []
        for i in (1, 2, 3):
            P = st[f"rigid_object/cube_{i}/root_pose"][:].astype(np.float64)
            rot = Rotation.from_quat(P[:, [4, 5, 6, 3]])
            self.cubes.append((P[:, :3], Slerp(self.u, rot)))

    def at(self, u):
        u = float(np.clip(u, 0, self.n - 1))
        q = self.q(u)
        Ts = [self.base @ T for T in fk_links(q[:7])]
        hand = Ts[-1]
        self.links = {f"panda_link{i}": T for i, T in enumerate(Ts[:8])}
        cubes = []
        for pos, sl in self.cubes:
            T = np.eye(4)
            T[:3, :3] = sl(u).as_matrix()
            T[:3, 3] = [np.interp(u, self.u, pos[:, a]) for a in range(3)]
            cubes.append(T)
        return hand, q, cubes


def build_scene(R, dome_intensity=3000.0):
    """Isaac Lab stack env: table at (0.5,0,0) yawed 90 deg, ground plane at z=-1.05, blocks, grey dome light."""
    from isaacsim.storage.native import get_assets_root_path
    from pxr import Gf, UsdGeom, UsdLux

    stage, nuc = R.stage, get_assets_root_path() + "/Isaac"
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)

    def ref(path, usd, T):
        x = UsdGeom.Xform.Define(stage, path)
        op = x.AddTransformOp()
        op.Set(Gf.Matrix4d(T.T.tolist()))
        stage.DefinePrim(path + "/asset", "Xform").GetReferences().AddReference(usd)
        return op

    ref("/World/Table", nuc + "/Props/Mounts/SeattleLabTable/table_instanceable.usd", pose7([0.5, 0, 0, 0.707, 0, 0, 0.707]))
    ref("/World/GroundPlane", nuc + "/Environments/Grid/default_environment.usd", pose7([0, 0, -1.05, 1, 0, 0, 0]))
    cube_ops = [ref(f"/World/Cube_{i}", nuc + f"/Props/Blocks/{c}_block.usd", np.eye(4))
                for i, c in ((1, "blue"), (2, "red"), (3, "green"))]
    dl = UsdLux.DomeLight.Define(stage, "/World/DomeLight")
    dl.CreateIntensityAttr(dome_intensity)
    dl.CreateColorAttr(Gf.Vec3f(0.75, 0.75, 0.75))
    for _ in range(30):
        R.app.update()
    return cube_ops


def render_demo(R, cube_ops, demo, speedup, duty, shake, max_sub):
    F = int(round(speedup * N_SUB))
    E = max(1, int(round(duty * F)))
    total = (demo.n - 1) * N_SUB
    centers = [(k + 1) * F for k in range(max(0, (total - F) // F))]
    centers = [c for c in centers if c + E - E // 2 < total]
    sub_dt = SUB_DT_TELEOP / speedup  # real seconds per substep
    sel = np.arange(E) if (max_sub is None or E <= max_sub) else np.unique(np.r_[np.linspace(0, E - 1, max_sub).round(), E // 2]).astype(int)

    def set_state(g):
        hand, q, cubes = demo.at(g / N_SUB)
        cam_gl = hand @ HAND_FROM_CAM
        th = shake_rotvec(shake, (g + 1) * sub_dt) if shake is not None else np.zeros(3)
        Rs = np.eye(4)
        Rs[:3, :3] = Rotation.from_rotvec(th).as_matrix()
        cam_cv = cam_gl @ Rs @ CV2GL
        R.set_pose(cam_cv, cam_gl @ CV2GL, (q[7], q[8]))
        R.set_arm(demo.links)
        for op, T in zip(cube_ops, cubes):
            R._set(op, T)
        return cam_cv, q, th

    out = dict(gt=[], blur=[], depth=[], depth_blur=[], poses=[], mid=[], qpos=[], qvel=[], shake_mid=[])
    if centers:  # settle RTX history at the first pose
        set_state(centers[0] - E // 2)
        for _ in range(4):
            R.rep.orchestrator.step(rt_subframes=8, delta_time=0.0, pause_timeline=True)
    for c in centers:
        g0 = c - E // 2
        acc, acc_d, poses = 0.0, 0.0, []
        for j in range(E):  # poses at every substep (for exp_poses / cam_vel), renders at `sel`
            if j in sel:
                cam_cv, q, th = set_state(g0 + j)
                lin, d = R.render()
                acc, acc_d = acc + lin, acc_d + d
                if j == E // 2:
                    out["gt"].append(linear_to_srgb(lin))
                    out["depth"].append(d)
                    out["mid"].append(cam_cv)
                    out["qpos"].append(q[:7])
                    out["qvel"].append(demo.q(c / N_SUB, 1)[:7] / (N_SUB * SUB_DT_TELEOP) * speedup)  # rad/s real time
                    out["shake_mid"].append(th)
            else:
                hand, _, _ = demo.at((g0 + j) / N_SUB)
                th = shake_rotvec(shake, (g0 + j + 1) * sub_dt) if shake is not None else np.zeros(3)
                Rs = np.eye(4)
                Rs[:3, :3] = Rotation.from_rotvec(th).as_matrix()
                cam_cv = hand @ HAND_FROM_CAM @ Rs @ CV2GL
            poses.append(cam_cv)
        out["blur"].append(linear_to_srgb(acc / len(sel)))
        out["depth_blur"].append((acc_d / len(sel)).astype(np.float32))
        out["poses"].append(np.stack(poses))
    return out, dict(F=F, E=E, sub_dt=sub_dt, renders=len(sel))


def save_clip(out_split, clip, o, meta, speedup, duty, shake, fps=20.0):
    for sub in ("gt", "blur", "depth", "depth_blur"):
        os.makedirs(osp.join(out_split, sub, clip), exist_ok=True)
    os.makedirs(osp.join(out_split, "kinematics"), exist_ok=True)
    T, E, sub_dt = len(o["gt"]), meta["E"], meta["sub_dt"]
    idx = np.linspace(0, E - 1, N_KIN).round().astype(int)
    exp_poses = np.stack([p[idx] for p in o["poses"]])
    mids = np.stack(o["mid"])
    rel = np.einsum("tij,tnjk->tnik", np.stack([pose_inv(m) for m in mids]), exp_poses)
    rel_twist = np.concatenate([rel[..., :3, 3], Rotation.from_matrix(rel[..., :3, :3].reshape(-1, 3, 3)).as_rotvec().reshape(T, N_KIN, 3)], -1)
    vel = np.zeros((T, 6))
    for t in range(T):
        P = o["poses"][t]
        a, b = max(0, E // 2 - 1), min(len(P) - 1, E // 2 + 1)
        if b > a:
            Tr = pose_inv(P[a]) @ P[b]
            vel[t] = np.r_[Tr[:3, 3], Rotation.from_matrix(Tr[:3, :3]).as_rotvec()] / ((b - a) * sub_dt)
    stats = [blur_extent_px(o["depth"][t].astype(np.float64), K, o["poses"][t], mids[t]) for t in range(T)]
    for t in range(T):
        name = f"{t:08d}.png"
        cv2.imwrite(osp.join(out_split, "gt", clip, name), o["gt"][t][..., ::-1])
        cv2.imwrite(osp.join(out_split, "blur", clip, name), o["blur"][t][..., ::-1])
        cv2.imwrite(osp.join(out_split, "depth", clip, name), np.clip(o["depth"][t] * 1000, 0, 65535).round().astype(np.uint16))
        cv2.imwrite(osp.join(out_split, "depth_blur", clip, name), np.clip(o["depth_blur"][t] * 1000, 0, 65535).round().astype(np.uint16))
    np.savez_compressed(
        osp.join(out_split, "kinematics", f"{clip}.npz"),
        K=K.astype(np.float32), image_hw=np.array([256, 256]), mid_pose=mids.astype(np.float32),
        exp_poses=exp_poses.astype(np.float32), exp_times=((idx - E // 2) * sub_dt).astype(np.float32),
        rel_twist=rel_twist.astype(np.float32), cam_vel=vel.astype(np.float32),
        qpos=np.stack(o["qpos"]).astype(np.float32), qvel=np.stack(o["qvel"]).astype(np.float32),
        blur_px=np.array([s["full"] for s in stats], np.float32), blur_px_p95=np.array([s["full_p95"] for s in stats], np.float32),
        blur_px_rot=np.array([s["rot"] for s in stats], np.float32), blur_px_trans=np.array([s["trans"] for s in stats], np.float32),
        exposure_s=np.float32(E * sub_dt), frame_dt_s=np.float32(1.0 / fps), speedup=np.float32(speedup), duty=np.float32(duty),
        shake_amp_deg=np.float32(shake["amp_deg"] if shake is not None else 0.0),
        shake_rotvec_mid=np.stack(o["shake_mid"]).astype(np.float32), scene=np.array("isaaclab_stack"),
    )
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hdf5", default=osp.join(REPO, "data/isaaclab_stack/dataset.hdf5"))
    ap.add_argument("--version", default="v1", choices=["v1", "v2"])
    ap.add_argument("--out", default=None, help="default data/isaaclab_stack_<version>")
    ap.add_argument("--demos", nargs="*", default=None, help="default: all demos in the file")
    ap.add_argument("--speedup", type=float, nargs=2, default=[1.0, 4.0])
    ap.add_argument("--duty", type=float, nargs=2, default=[0.5, 1.0])
    ap.add_argument("--shake_deg", type=float, nargs=2, default=[0.0, 5.0], help="v2 only")
    ap.add_argument("--shake_hz", type=float, nargs=2, default=[2.0, 12.0])
    ap.add_argument("--rt_subframes", type=int, default=2)
    ap.add_argument("--max_sub", type=int, default=None)
    ap.add_argument("--max_steps", type=int, default=None, help="debug: truncate demos")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    out = args.out or osp.join(REPO, f"data/isaaclab_stack_{args.version}")
    out_split = osp.join(out, "test")
    os.makedirs(out_split, exist_ok=True)
    logf = open(osp.join(out, "progress.log"), "a")  # Kit swallows stdout
    f = h5py.File(args.hdf5, "r")
    demos = args.demos or sorted(f["data"].keys(), key=lambda s: int(s.split("_")[1]))

    R = Renderer(None, 256, 2, args.rt_subframes, dome=0.0, full_arm=True)
    cube_ops = build_scene(R)
    fk0 = fk_links(np.zeros(7))  # FK must reproduce the asset's link frames at zero joints
    fk_err = max(float(np.abs(fk0[i] - R.rest[f"panda_link{i}"]).max()) for i in range(8) if f"panda_link{i}" in R.rest)
    fk_err = max(fk_err, float(np.abs(fk0[-1] - R.rest["panda_hand"]).max()))
    logf.write(json.dumps(dict(fk_vs_asset_max_abs_err=round(fk_err, 5), links=sorted(R.rest))) + "\n")
    rng = np.random.default_rng(args.seed)
    meta_lines = []
    for dk in demos:
        t0 = time.time()
        speedup, duty = float(rng.uniform(*args.speedup)), float(rng.uniform(*args.duty))  # same draws for v1 and v2
        shake = make_shake(np.random.default_rng([args.seed, int(dk.split("_")[1])]), args.shake_deg, args.shake_hz) if args.version == "v2" else None
        demo = Demo(f[f"data/{dk}"])
        if args.max_steps:
            demo.n = min(demo.n, args.max_steps)
        o, meta = render_demo(R, cube_ops, demo, speedup, duty, shake, args.max_sub)
        if len(o["gt"]) < 3:
            continue
        clip = f"isaaclab_stack__{dk}"
        stats = save_clip(out_split, clip, o, meta, speedup, duty, shake)
        meta_lines.append(f"{clip} {len(o['gt'])} (256,256,3) 00000000 1")
        rec = dict(clip=clip, frames=len(o["gt"]), speedup=round(speedup, 3), duty=round(duty, 3), E=meta["E"], renders_per_frame=meta["renders"],
                   shake_deg=round(shake["amp_deg"], 2) if shake else 0.0, blur_px_mean=round(float(np.mean([s["full"] for s in stats])), 2),
                   near_frac_max=round(max(float((d[:176] < 0.04).mean()) for d in o["depth"]), 4), sec=round(time.time() - t0, 1))
        logf.write(json.dumps(rec) + "\n")
        logf.flush()
        with open(osp.join(out, "meta_info_test.txt"), "w") as fo:
            fo.write("\n".join(meta_lines) + "\n")
    R.close()


if __name__ == "__main__":
    main()
