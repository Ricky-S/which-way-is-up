"""True orientation of every photo of the study's scenes, from the true cameras alone (no model, no image content). CPU.

The scene's up direction is fitted to all its cameras (rotbench.geometry.fit_up); each photo's stored orientation s is the quarter
turn closest to the direction in which that up points in the photo; photos whose camera looks almost straight up or down (up projects
to less than 0.5 on the image plane) have no defined roll and are flagged. Writes <out>/gt_orientation.json.
Usage: python gt_orientation.py
"""
import json
import os.path as osp

import numpy as np

from rotbench import data
from rotbench.config import STUDY, out_path
from rotbench.geometry import fit_up, roll_labels


def main():
    scenes = [(ds, sc) for ds, scs in STUDY["scenes"].items() for sc in scs] + [("eth3d", sc) for sc in STUDY["own_rotated"]]
    res = {}
    for ds, sc in sorted(scenes, key=lambda x: (["dtu", "eth3d", "tnt"].index(x[0]), x[1])):
        names, Rs = data.all_cameras(ds, sc)
        u = fit_up(Rs)
        theta, s, mag = roll_labels(Rs, u)
        paths, R12, _, _ = data.load_set(ds, sc)
        theta12, s12, mag12 = roll_labels(R12, u)
        res[f"{ds}/{sc}"] = dict(up=u.round(6).tolist(), n_all=len(Rs),
                                 all=dict(names=names, theta=np.round(theta, 1).tolist(), s=s.tolist(), proj=np.round(mag, 3).tolist()),
                                 seq12=dict(frames=[osp.basename(p) for p in paths], theta=np.round(theta12, 1).tolist(),
                                            s=s12.tolist(), proj=np.round(mag12, 3).tolist()))
        print(f"{ds:5s} {sc:14s} {len(Rs):4d} photos: rotated {int(np.sum((s != 0) & (mag >= 0.5))):3d}, no defined roll "
              f"{int(np.sum(mag < 0.5)):3d}")
    with open(out_path("gt_orientation.json"), "w") as fh:
        json.dump(res, fh, indent=1)
    print("wrote", out_path("gt_orientation.json"))


if __name__ == "__main__":
    main()
