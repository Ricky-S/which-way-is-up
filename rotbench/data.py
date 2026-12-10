"""Datasets: the photos of each 12-photo set with their true cameras, and the photos as every model and fix receives them."""
import glob
import os.path as osp
import struct

import numpy as np
from PIL import Image

from .config import PATHS, STUDY

NV = STUDY["photos_per_set"]
DTU_VIEWS = 49                     # DTU's 49-view ring
ETH3D_LONG_SIDE = 2000             # ETH3D photos are reduced once to this long side, for every model and fix


def ds_path(*p):
    return osp.join(PATHS["datasets"], *p)


def photo_indices(n, phase=0, nv=NV):
    """Evenly spaced positions round(linspace(0, n-1, nv)) in capture order, shifted by phase/3 of the spacing (set 0, 1, 2)."""
    step = (n - 1) / (nv - 1)
    idx = np.clip(np.round(np.linspace(0, n - 1, nv) + phase * step / 3), 0, n - 1).astype(int)
    return sorted(set(idx.tolist()))


def _rq3(M):
    """RQ decomposition of a 3x3 matrix: M = K R with K upper triangular (positive diagonal) and R a rotation."""
    P = np.array([[0., 0, 1], [0, 1, 0], [1, 0, 0]])
    Qh, Rh = np.linalg.qr((P @ M).T)
    R = P @ Rh.T @ P
    Q = P @ Qh.T
    S = np.diag(np.sign(np.diag(R)) + (np.diag(R) == 0))
    R = R @ S
    Q = S @ Q
    if np.linalg.det(Q) < 0:
        Q, R = -Q, -R
    return R, Q


def _qvec2rot(q):
    w, x, y, z = q
    return np.array([[1 - 2 * y * y - 2 * z * z, 2 * x * y - 2 * w * z, 2 * x * z + 2 * w * y],
                     [2 * x * y + 2 * w * z, 1 - 2 * x * x - 2 * z * z, 2 * y * z - 2 * w * x],
                     [2 * x * z - 2 * w * y, 2 * y * z + 2 * w * x, 1 - 2 * x * x - 2 * y * y]])


def _colmap_images_bin(path):
    """COLMAP images.bin -> list of (name, R_w2c, t_w2c)."""
    out = []
    with open(path, "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]
        for _ in range(n):
            vals = struct.unpack("<idddddddi", fh.read(64))
            q, t = np.array(vals[1:5]), np.array(vals[5:8])
            name = b""
            while True:
                c = fh.read(1)
                if c == b"\x00":
                    break
                name += c
            npts = struct.unpack("<Q", fh.read(8))[0]
            fh.seek(24 * npts, 1)
            out.append((name.decode(), _qvec2rot(q), t))
    return out


def eth3d_records(scene):
    """(name, R_w2c, t_w2c) of every photo of an ETH3D scene (undistorted calibration), sorted by name."""
    d = ds_path("ETH3D_hires", scene)
    with open(osp.join(d, "dslr_calibration_undistorted", "images.txt")) as fh:
        lines = [ln for ln in fh if not ln.startswith("#")]
    recs = []
    for k in range(0, len(lines), 2):
        p = lines[k].split()
        if len(p) < 10:
            continue
        recs.append((p[9], _qvec2rot(np.array(list(map(float, p[1:5])))), np.array(list(map(float, p[5:8])))))
    recs.sort(key=lambda r: r[0])
    return recs


def tnt_records(scene):
    """(image path, R_w2c, C) of every photo of a Tanks and Temples scene, sorted by name. Train ships no COLMAP .log file, so its
    cameras come from its COLMAP model (sparse/0/images.bin); the .log files of the other scenes are COLMAP results as well."""
    d = ds_path("TNT", scene)
    if not osp.exists(osp.join(d, f"{scene}_COLMAP_SfM.log")):
        recs = sorted(_colmap_images_bin(osp.join(d, "sparse", "0", "images.bin")), key=lambda r: r[0])
        return [(osp.join(d, "images", nm), R, -R.T @ t) for nm, R, t in recs]
    with open(osp.join(d, f"{scene}_COLMAP_SfM.log")) as fh:
        vals = [ln.split() for ln in fh if ln.strip()]
    mats = [np.array([list(map(float, r)) for r in vals[k + 1:k + 5]]) for k in range(0, len(vals), 5)]
    imgs = sorted(glob.glob(osp.join(d, "images", "*.jpg")))
    assert len(imgs) == len(mats), (scene, len(imgs), len(mats))
    return [(p, m[:3, :3].T, m[:3, 3]) for p, m in zip(imgs, mats)]


def load_set(ds, scene, phase=0):
    """One set: photo paths, true world-to-camera rotations R (N,3,3), true camera centres C (N,3) and the photos' names
    (ETH3D: as written in images.txt, e.g. 'dslr_images_undistorted/DSC_0270.JPG'; DTU, TNT: file names)."""
    if ds == "dtu":
        assert phase == 0
        d = ds_path("DTU", scene)
        cams = np.load(osp.join(d, "cameras.npz"))
        imgs = sorted(glob.glob(osp.join(d, "images", "*.png")))
        Rs, Cs, paths = [], [], []
        for i in photo_indices(min(DTU_VIEWS, len(imgs))):
            P = cams[f"world_mat_{i}"][:3, :4]
            K, R = _rq3(P[:, :3])
            t = np.linalg.solve(K, P[:, 3])
            Rs.append(R)
            Cs.append(-R.T @ t)
            paths.append(imgs[i])
        return paths, np.array(Rs), np.array(Cs), [osp.basename(p) for p in paths]
    if ds == "eth3d":
        recs = eth3d_records(scene)
        idx = photo_indices(len(recs), phase)
        names = [recs[i][0] for i in idx]
        return ([ds_path("ETH3D_hires", scene, "images", nm) for nm in names], np.array([recs[i][1] for i in idx]),
                np.array([-recs[i][1].T @ recs[i][2] for i in idx]), names)
    assert ds == "tnt" and phase == 0
    recs = tnt_records(scene)
    idx = photo_indices(len(recs))
    paths = [recs[i][0] for i in idx]
    return paths, np.array([recs[i][1] for i in idx]), np.array([recs[i][2] for i in idx]), [osp.basename(p) for p in paths]


def all_cameras(ds, scene):
    """(names, R_w2c) of every true camera of a scene, in the order load_set reads them (for the orientation labels)."""
    if ds == "dtu":
        d = ds_path("DTU", scene)
        cams = np.load(osp.join(d, "cameras.npz"))
        imgs = sorted(glob.glob(osp.join(d, "images", "*.png")))
        Rs = [_rq3(cams[f"world_mat_{i}"][:3, :3])[1] for i in range(min(DTU_VIEWS, len(imgs)))]
        return [osp.basename(p) for p in imgs[:len(Rs)]], np.array(Rs)
    if ds == "eth3d":
        recs = eth3d_records(scene)
        return [r[0] for r in recs], np.array([r[1] for r in recs])
    recs = tnt_records(scene)
    return [osp.basename(r[0]) for r in recs], np.array([r[1] for r in recs])


def open_photos(paths, ds):
    """The photos as RGB PIL images (ETH3D reduced once to a 2000-pixel long side with LANCZOS; DTU and TNT as stored)."""
    ims = []
    for p in paths:
        im = Image.open(p).convert("RGB")
        if ds == "eth3d":
            s = ETH3D_LONG_SIDE / max(im.size)
            im = im.resize((round(im.size[0] * s), round(im.size[1] * s)), Image.Resampling.LANCZOS)
        ims.append(im)
    return ims
