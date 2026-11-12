"""Launch dataset generation over all slim LIBERO files in parallel, with a scene-disjoint test split.

Usage: python datagen/run_all.py --src data/libero_slim --out data/libero_blur_v1 --workers 16
"""
import argparse, glob, os, os.path as osp, re, subprocess, sys
from concurrent.futures import ThreadPoolExecutor

TEST_SCENES = {"KITCHEN_SCENE3", "KITCHEN_SCENE7", "LIVING_ROOM_SCENE4", "STUDY_SCENE3"}
HERE = osp.dirname(osp.abspath(__file__))


def split_of(path):
    m = re.match(r"([A-Z_]+SCENE\d+)_", osp.basename(path))
    return "test" if (m and m.group(1) in TEST_SCENES) else "train"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--train_demos", default="20")
    ap.add_argument("--test_demos", default="10")
    ap.add_argument("--extra", default="", help="extra args passed to gen_libero_blur.py")
    args = ap.parse_args()
    files = sorted(glob.glob(osp.join(args.src, "*", "*.hdf5")))
    os.makedirs(osp.join(args.out, "logs"), exist_ok=True)
    env = dict(os.environ, MUJOCO_GL="egl", PYOPENGL_PLATFORM="egl")

    def job(i_f):
        i, f = i_f
        sp = split_of(f)
        log = osp.join(args.out, "logs", f"{i:04d}.log")
        if osp.exists(log) and "DONE" in open(log).read():
            return
        cmd = [sys.executable, osp.join(HERE, "gen_libero_blur.py"), "--hdf5", f, "--out", args.out, "--split", sp,
               "--demos", args.train_demos if sp == "train" else args.test_demos, "--seed", str(1000 + i)] + args.extra.split()
        with open(log, "w") as fo:
            r = subprocess.run(cmd, stdout=fo, stderr=subprocess.STDOUT, env=env)
            fo.write("\nDONE\n" if r.returncode == 0 else f"\nFAILED {r.returncode}\n")
        print(f"[{i+1}/{len(files)}] {sp} {osp.basename(f)} rc={r.returncode}", flush=True)

    with ThreadPoolExecutor(args.workers) as ex:
        list(ex.map(job, enumerate(files)))
    # merge per-job meta files into DAVIDE-style meta_info files
    for sp in ("train", "test"):
        lines = []
        for m in sorted(glob.glob(osp.join(args.out, sp, "meta_info_*.txt"))):
            lines += [l for l in open(m).read().splitlines() if l.strip()]
        with open(osp.join(args.out, f"meta_info_{sp}.txt"), "w") as fo:
            fo.write("\n".join(sorted(lines)) + "\n")
        print(sp, len(lines), "clips")


if __name__ == "__main__":
    main()
