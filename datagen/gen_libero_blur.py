"""Generate a kinematics + depth conditioned motion-blur video dataset from LIBERO demos.

For each LIBERO demo we replay the recorded actions in MuJoCo at the physics rate (500 Hz),
render the wrist camera at every physics substep inside each exposure window, and average the
renders in *linear* intensity space to synthesise motion blur.

Output layout (DAVIDE-Benchmark compatible, one folder per clip):
    <out>/<split>/gt/<clip>/00000000.png        sharp RGB at exposure mid-point (uint8)
    <out>/<split>/blur/<clip>/00000000.png      blurred RGB (uint8)
    <out>/<split>/depth/<clip>/00000000.png     metric depth at mid-exposure, uint16 millimetres
    <out>/<split>/depth_blur/<clip>/00000000.png  metric depth averaged over the exposure, uint16 mm
    <out>/<split>/kinematics/<clip>.npz         camera / robot kinematics (see save_kinematics)
    <out>/<split>/meta_info.txt                 DAVIDE meta line: clip n (H,W,3) start interval

Time model: the robot is assumed to execute the demo `speedup` x faster than teleop.  The
video runs at `fps` (default 20 Hz). One video frame therefore spans `speedup * 25` physics
substeps, and the exposure covers `duty` of the frame interval.  All times stored in the npz
are in this sped-up "real" time.
"""
import argparse
import json
import os
import os.path as osp
import time

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

import cv2
import h5py
import numpy as np

from libero.libero import get_libero_path
from libero.libero.envs import OffScreenRenderEnv
from robosuite.utils import camera_utils as CU

CAM = "robot0_eye_in_hand"
N_KIN = 9  # number of resampled sub-exposure poses stored per frame (fixed across clips)


# ----------------------------------------------------------------------------- colour
def srgb_to_linear(x):
    x = x.astype(np.float32) / 255.0
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(x):
    x = np.clip(x, 0.0, 1.0)
    y = np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - 0.055)
    return np.clip(np.round(y * 255.0), 0, 255).astype(np.uint8)


# ----------------------------------------------------------------------------- geometry
def pose_inv(T):
    Ti = np.eye(4)
    Ti[:3, :3] = T[:3, :3].T
    Ti[:3, 3] = -T[:3, :3].T @ T[:3, 3]
    return Ti


def rotvec(Rm):
    """axis-angle of a rotation matrix"""
    c = np.clip((np.trace(Rm) - 1) / 2, -1, 1)
    th = np.arccos(c)
    if th < 1e-8:
        return np.zeros(3)
    w = np.array([Rm[2, 1] - Rm[1, 2], Rm[0, 2] - Rm[2, 0], Rm[1, 0] - Rm[0, 1]]) / (2 * np.sin(th))
    return w * th


def blur_extent_px(depth, K, poses_wc, mid_wc, grid=24):
    """Per-frame blur statistics from depth + poses (static-scene assumption).

    Back-projects a grid of pixels at mid-exposure, re-projects them into every sub-exposure camera
    and measures the trajectory length in pixels. Also returns rotation-only / translation-only parts.
    """
    H, W = depth.shape
    ys, xs = np.meshgrid(np.linspace(0, H - 1, grid), np.linspace(0, W - 1, grid), indexing="ij")
    ys, xs = ys.round().astype(int).ravel(), xs.round().astype(int).ravel()
    z = depth[ys, xs]
    Kinv = np.linalg.inv(K)
    pc = (Kinv @ np.stack([xs, ys, np.ones_like(xs)], 0).astype(np.float64)) * z  # 3xN in mid cam
    out = {}
    for mode in ("full", "rot", "trans"):
        uv = []
        for Tw in poses_wc:
            Trel = pose_inv(Tw) @ mid_wc  # mid-cam -> sub-cam
            Rr, tr = Trel[:3, :3], Trel[:3, 3]
            if mode == "rot":
                tr = np.zeros(3)
            if mode == "trans":
                Rr = np.eye(3)
            p = Rr @ pc + tr[:, None]
            q = K @ p
            uv.append(q[:2] / np.clip(q[2:], 1e-6, None))
        uv = np.stack(uv, 0)  # S x 2 x N
        seg = np.linalg.norm(np.diff(uv, axis=0), axis=1).sum(0)  # path length per point
        out[mode] = float(seg.mean())
        if mode == "full":
            out["full_p95"] = float(np.percentile(seg, 95))
    return out


# ----------------------------------------------------------------------------- camera-mount shake (v2)
def quat_mul(a, b):  # wxyz (MuJoCo convention)
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def rotvec_to_quat(r):
    th = np.linalg.norm(r)
    if th < 1e-12:
        return np.array([1.0, 0, 0, 0])
    return np.concatenate([[np.cos(th / 2)], np.sin(th / 2) * r / th])


def make_shake(rng, amp_deg_range, freq_range, n_sines=3):
    """Smooth random rotation offset of the camera w.r.t. its mount: theta(t) = sum_i a_i sin(2 pi f_i t + phi_i)
    per axis (axes = MuJoCo camera frame), normalised so the per-axis peak magnitude is ~amp_deg."""
    amp = np.radians(rng.uniform(*amp_deg_range))
    f = rng.uniform(*freq_range, size=(3, n_sines))
    ph = rng.uniform(0, 2 * np.pi, size=(3, n_sines))
    w = rng.uniform(0.3, 1.0, size=(3, n_sines))
    w = w / w.sum(1, keepdims=True) * amp
    return dict(amp_deg=float(np.degrees(amp)), f=f, ph=ph, w=w)


def shake_rotvec(sh, t):
    return (sh["w"] * np.sin(2 * np.pi * sh["f"] * t + sh["ph"])).sum(1)


# ----------------------------------------------------------------------------- env
def make_env(bddl_rel, H, W):
    bddl = osp.join(get_libero_path("bddl_files"), bddl_rel.split("bddl_files/")[-1])
    env = OffScreenRenderEnv(
        bddl_file_name=bddl,
        camera_names=[CAM],
        camera_heights=64,  # observation cameras are not used; we render ourselves
        camera_widths=64,
    )
    env.seed(0)
    env.reset()
    return env


def render(sim, H, W):
    rgb, dep = sim.render(width=W, height=H, camera_name=CAM, depth=True)
    rgb = rgb[::-1].copy()
    dep = CU.get_real_depth_map(sim, dep[::-1]).astype(np.float32)
    return rgb, dep


def cam_pose(sim):
    return CU.get_camera_extrinsic_matrix(sim, CAM)  # camera->world, OpenCV axes


# ----------------------------------------------------------------------------- main per-demo
def process_demo(env, states, actions, args, speedup, duty, rng, shake=None):
    renv = env.env  # underlying robosuite env
    sim = renv.sim
    H, W = args.height, args.width
    n_sub = int(round(renv.control_timestep / renv.model_timestep))  # 25
    F = int(round(speedup * n_sub))  # substeps per video frame
    E = max(1, int(round(duty * F)))  # substeps in exposure
    total = len(actions) * n_sub
    n_frames = (total - F) // F
    # exposure window of frame k: substeps [c_k - E//2, c_k - E//2 + E), GT at c_k
    centers = [(k + 1) * F for k in range(n_frames)]  # first exposure starts after >= F/2 substeps
    centers = [c for c in centers if c + E - E // 2 < total]
    n_frames = len(centers)
    win = {}
    for k, c in enumerate(centers):
        for g in range(c - E // 2, c - E // 2 + E):
            win.setdefault(g, []).append(k)

    acc = [np.zeros((H, W, 3), np.float32) for _ in range(n_frames)]
    acc_d = [np.zeros((H, W), np.float64) for _ in range(n_frames)]  # metric depth summed over exposure
    cnt = np.zeros(n_frames, np.int32)
    poses = [[] for _ in range(n_frames)]
    gt = [None] * n_frames
    depth = [None] * n_frames
    mid_pose = [None] * n_frames
    qpos = [None] * n_frames
    qvel = [None] * n_frames
    robot = renv.robots[0]

    cid = sim.model.camera_name2id(CAM)
    q0 = sim.model.cam_quat[cid].copy()
    sub_dt = renv.model_timestep / speedup  # real seconds per substep
    shake_mid = [np.zeros(3) for _ in range(n_frames)]
    renv.sim.set_state_from_flattened(states[0])
    sim.forward()
    drift = []
    g = 0
    for t, a in enumerate(actions):
        if args.reset_each_step and t > 0:
            before = sim.get_state().flatten().copy()
            drift.append(float(np.abs(before[1:] - states[t][1:]).max()))
            sim.set_state_from_flattened(states[t])
            sim.forward()
        policy_step = True
        for i in range(n_sub):
            sim.forward()
            renv._pre_action(a, policy_step)
            sim.step()
            policy_step = False
            if shake is not None:
                th = shake_rotvec(shake, (g + 1) * sub_dt)
                sim.model.cam_quat[cid] = quat_mul(q0, rotvec_to_quat(th))
            sim.forward()
            if g in win:
                rgb, dep = render(sim, H, W)
                lin = srgb_to_linear(rgb)
                P = cam_pose(sim)
                for k in win[g]:
                    acc[k] += lin
                    acc_d[k] += dep
                    cnt[k] += 1
                    poses[k].append(P)
                    if g == centers[k]:
                        gt[k], depth[k], mid_pose[k] = rgb, dep, P
                        if shake is not None:
                            shake_mid[k] = th
                        qpos[k] = np.array(sim.data.qpos[robot._ref_joint_pos_indexes])
                        qvel[k] = np.array(sim.data.qvel[robot._ref_joint_vel_indexes])
            g += 1

    blur = [linear_to_srgb(acc[k] / cnt[k]) for k in range(n_frames)]
    depth_blur = [(acc_d[k] / cnt[k]).astype(np.float32) for k in range(n_frames)]
    sim.model.cam_quat[cid] = q0  # env is reused across demos
    sim.forward()
    meta = dict(shake_mid=np.stack(shake_mid) if n_frames else np.zeros((0, 3)),
                shake_amp_deg=float(shake["amp_deg"]) if shake is not None else 0.0, n_sub=n_sub, F=F, E=E, sub_dt=sub_dt, drift_max=float(max(drift) if drift else 0.0))
    return gt, blur, depth, depth_blur, poses, mid_pose, qpos, qvel, meta


def save_clip(out_split, clip, gt, blur, depth, depth_blur, poses, mid_pose, qpos, qvel, meta, K, speedup, duty, fps):
    for sub in ("gt", "blur", "depth", "depth_blur"):
        os.makedirs(osp.join(out_split, sub, clip), exist_ok=True)
    os.makedirs(osp.join(out_split, "kinematics"), exist_ok=True)
    T = len(gt)
    E = meta["E"]
    idx = np.linspace(0, E - 1, N_KIN).round().astype(int)
    exp_poses = np.stack([np.stack(p)[idx] for p in poses])  # T x N_KIN x 4 x 4
    exp_times = (idx - (E // 2)) * meta["sub_dt"]  # relative to mid, seconds
    mids = np.stack(mid_pose)
    # relative motion during exposure, expressed in mid-camera frame: T_mid^-1 T_sub
    rel = np.einsum("tij,tnjk->tnik", np.stack([pose_inv(m) for m in mids]), exp_poses)
    rel_twist = np.zeros((T, N_KIN, 6), np.float32)
    for t in range(T):
        for n in range(N_KIN):
            rel_twist[t, n, :3] = rel[t, n, :3, 3]
            rel_twist[t, n, 3:] = rotvec(rel[t, n, :3, :3])
    # instantaneous camera velocity at mid (camera frame) from the full-rate exposure poses
    vel = np.zeros((T, 6), np.float32)
    for t in range(T):
        P = np.stack(poses[t])
        if len(P) >= 2:
            a, b = P[max(0, E // 2 - 1)], P[min(len(P) - 1, E // 2 + 1)]
            dt = (min(len(P) - 1, E // 2 + 1) - max(0, E // 2 - 1)) * meta["sub_dt"]
            Tr = pose_inv(a) @ b
            vel[t, :3] = Tr[:3, 3] / dt
            vel[t, 3:] = rotvec(Tr[:3, :3]) / dt
    stats = [blur_extent_px(depth[t], K, np.stack(poses[t]), mids[t]) for t in range(T)]
    for t in range(T):
        name = f"{t:08d}.png"
        cv2.imwrite(osp.join(out_split, "gt", clip, name), gt[t][..., ::-1])
        cv2.imwrite(osp.join(out_split, "blur", clip, name), blur[t][..., ::-1])
        d_mm = np.clip(depth[t] * 1000.0, 0, 65535).round().astype(np.uint16)
        cv2.imwrite(osp.join(out_split, "depth", clip, name), d_mm)
        db_mm = np.clip(depth_blur[t] * 1000.0, 0, 65535).round().astype(np.uint16)
        cv2.imwrite(osp.join(out_split, "depth_blur", clip, name), db_mm)
    np.savez_compressed(
        osp.join(out_split, "kinematics", f"{clip}.npz"),
        K=K.astype(np.float32),
        image_hw=np.array(gt[0].shape[:2]),
        mid_pose=mids.astype(np.float32),  # T x 4 x 4 camera->world (OpenCV axes)
        exp_poses=exp_poses.astype(np.float32),  # T x N_KIN x 4 x 4 camera->world during exposure
        exp_times=exp_times.astype(np.float32),  # N_KIN, seconds relative to mid-exposure
        rel_twist=rel_twist,  # T x N_KIN x 6 [t(3), rotvec(3)] of sub-pose in mid-cam frame
        cam_vel=vel,  # T x 6 [v (m/s), w (rad/s)] in camera frame at mid-exposure
        qpos=np.stack(qpos).astype(np.float32),  # T x 7 joint positions
        qvel=np.stack(qvel).astype(np.float32) * speedup,  # T x 7 joint velocities (real time)
        blur_px=np.array([s["full"] for s in stats], np.float32),
        blur_px_p95=np.array([s["full_p95"] for s in stats], np.float32),
        blur_px_rot=np.array([s["rot"] for s in stats], np.float32),
        blur_px_trans=np.array([s["trans"] for s in stats], np.float32),
        exposure_s=np.float32(meta["E"] * meta["sub_dt"]),
        frame_dt_s=np.float32(1.0 / fps),
        speedup=np.float32(speedup),
        duty=np.float32(duty),
        shake_amp_deg=np.float32(meta["shake_amp_deg"]),  # camera-mount shake amplitude (0 = none)
        shake_rotvec_mid=meta["shake_mid"].astype(np.float32),  # T x 3 mount-shake offset at mid (MuJoCo cam axes)
    )
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hdf5", required=True, nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", default="train")
    ap.add_argument("--height", type=int, default=256)
    ap.add_argument("--width", type=int, default=256)
    ap.add_argument("--demos", type=str, default="all", help="'all' or comma list of indices or 'N' for first N")
    ap.add_argument("--speedup", type=float, nargs=2, default=[1.0, 4.0], help="uniform range per clip")
    ap.add_argument("--duty", type=float, nargs=2, default=[0.5, 1.0], help="exposure / frame interval")
    ap.add_argument("--fps", type=float, default=20.0)
    ap.add_argument("--reset_each_step", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--shake_deg", type=float, nargs=2, default=None, help="per-clip shake amplitude range (deg); off if unset")
    ap.add_argument("--shake_hz", type=float, nargs=2, default=[2.0, 12.0])
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    out_split = osp.join(args.out, args.split)
    os.makedirs(out_split, exist_ok=True)
    meta_lines, log = [], []
    for path in args.hdf5:
        f = h5py.File(path, "r")
        data = f["data"]
        bddl = data.attrs["bddl_file_name"]
        task = osp.basename(path).replace("_demo.hdf5", "")
        suite = osp.basename(osp.dirname(path))
        demos = sorted(data.keys(), key=lambda s: int(s.split("_")[1]))
        if args.demos != "all":
            demos = demos[: int(args.demos)] if args.demos.isdigit() else [f"demo_{i}" for i in args.demos.split(",")]
        env = make_env(bddl, args.height, args.width)
        K = CU.get_camera_intrinsic_matrix(env.env.sim, CAM, args.height, args.width)
        for dk in demos:
            t0 = time.time()
            speedup = float(rng.uniform(*args.speedup))
            duty = float(rng.uniform(*args.duty))
            states, actions = data[dk]["states"][:], data[dk]["actions"][:]
            env.reset()
            shake = None
            if args.shake_deg is not None:  # separate rng so speedup/duty draws stay identical to v1
                shake = make_shake(np.random.default_rng([args.seed, int(dk.split("_")[1])]), args.shake_deg, args.shake_hz)
            res = process_demo(env, states, actions, args, speedup, duty, rng, shake)
            gt, blur, depth, depth_blur, poses, mid_pose, qpos, qvel, meta = res
            if len(gt) < 3:
                continue
            clip = f"{suite}__{task}__{dk}"
            stats = save_clip(out_split, clip, gt, blur, depth, depth_blur, poses, mid_pose, qpos, qvel, meta, K, speedup, duty, args.fps)
            H, W = args.height, args.width
            meta_lines.append(f"{clip} {len(gt)} ({H},{W},3) 00000000 1")
            rec = dict(clip=clip, frames=len(gt), speedup=speedup, duty=duty, shake_deg=meta["shake_amp_deg"], E=meta["E"], drift=meta["drift_max"],
                       blur_px_mean=float(np.mean([s["full"] for s in stats])), sec=time.time() - t0)
            log.append(rec)
            print(json.dumps(rec), flush=True)
        env.close()
        f.close()
    with open(osp.join(out_split, f"meta_info_{args.seed}.txt"), "w") as fo:
        fo.write("\n".join(meta_lines) + "\n")
    with open(osp.join(out_split, f"gen_log_{args.seed}.jsonl"), "w") as fo:
        fo.write("\n".join(json.dumps(r) for r in log) + "\n")


if __name__ == "__main__":
    main()
