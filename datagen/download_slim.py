"""Download LIBERO hdf5 files from HF one at a time, keep only states/actions/attrs, delete the raw file."""
import json, os, os.path as osp, subprocess, sys, urllib.request
import h5py

REPO = "https://huggingface.co/datasets/yifengzhu-hf/LIBERO-datasets"
out_root = sys.argv[1]
suites = sys.argv[2:]
for s in suites:
    files = json.load(urllib.request.urlopen(f"https://huggingface.co/api/datasets/yifengzhu-hf/LIBERO-datasets/tree/main/{s}"))
    os.makedirs(osp.join(out_root, s), exist_ok=True)
    for fi in files:
        name = osp.basename(fi["path"])
        dst = osp.join(out_root, s, name)
        if osp.exists(dst):
            continue
        tmp = dst + ".raw"
        subprocess.run(["wget", "-q", "-O", tmp, f"{REPO}/resolve/main/{fi['path']}"], check=True)
        with h5py.File(tmp, "r") as fin, h5py.File(dst + ".part", "w") as fo:
            g = fo.create_group("data")
            for k, v in fin["data"].attrs.items():
                g.attrs[k] = v
            for dk in fin["data"]:
                dg = g.create_group(dk)
                for key in ("states", "actions"):
                    dg.create_dataset(key, data=fin["data"][dk][key][:], compression="gzip")
                for k, v in fin["data"][dk].attrs.items():
                    dg.attrs[k] = v
        os.replace(dst + ".part", dst)
        os.remove(tmp)
        print(s, name, flush=True)
