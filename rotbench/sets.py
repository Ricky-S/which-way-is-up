"""A 12-photo set with its true orientation labels, the settings (which photos are rotated, and how), and the list of runs."""
import json
import zlib

import numpy as np

from . import data
from .config import STUDY, out_path
from .geometry import rotate_cw

AMBIGUOUS_PROJ = 0.5     # a photo whose camera looks almost straight up or down (scene up projects to < 0.5) has no defined roll
_LABELS = None


def labels():
    """Orientation labels from the true cameras (gt_orientation.py writes them)."""
    global _LABELS
    if _LABELS is None:
        with open(out_path("gt_orientation.json")) as fh:
            _LABELS = json.load(fh)
    return _LABELS


class PhotoSet:
    """12 photos of one scene with their true cameras and orientation labels.

    s[i]       stored orientation of photo i in the dataset (0 = upright); clear[i] is False for photos without a defined roll,
               which are kept as stored and left out of the per-photo shares.
    upright[i] the turn that makes photo i upright (0 for photos without a defined roll)."""

    def __init__(self, ds, scene, phase=0):
        self.ds, self.scene, self.phase = ds, scene, phase
        self.paths, self.R_gt, self.C_gt, self.names = data.load_set(ds, scene, phase)
        g = labels()[f"{ds}/{scene}"]
        if ds == "eth3d":
            pos = {n: i for i, n in enumerate(g["all"]["names"])}
            self.s = np.array([g["all"]["s"][pos[n]] for n in self.names])
            self.proj = np.array([g["all"]["proj"][pos[n]] for n in self.names])
        else:
            assert phase == 0 and self.names == g["seq12"]["frames"], (ds, scene)
            self.s, self.proj = np.array(g["seq12"]["s"]), np.array(g["seq12"]["proj"])
        self.n = len(self.paths)
        self.clear = self.proj >= AMBIGUOUS_PROJ
        self.photos = data.open_photos(self.paths, ds)
        self.upright = np.where(self.clear, (4 - self.s) % 4, 0)


def setting_turns(ps, setting, seed):
    """a: the turn applied to each dataset photo to create the setting's input photos ('as stored' for the setting)."""
    rng = np.random.default_rng(zlib.crc32(f"{setting}|{seed}|{ps.ds}/{ps.scene}".encode()))
    u = ps.upright.copy()
    if setting == "R0":
        return u
    if setting == "R-nat":
        return np.zeros(ps.n, int)
    if setting == "R-all":
        return (u + int(rng.integers(1, 4))) % 4
    if setting == "R-min":
        a = u.copy()
        idx = rng.choice(ps.n, 3, replace=False)
        a[idx] = (u[idx] + rng.choice([1, 3], 3)) % 4
        return a
    if setting == "R-port":                                   # R-min's photos and turns, on portrait crops (setting_photos)
        return setting_turns(ps, "R-min", seed)
    if setting == "R-rand":
        return (u + rng.integers(0, 4, ps.n)) % 4
    raise ValueError(setting)


def setting_photos(ps, setting, seed):
    """The dataset photos a setting starts from: as stored, except in R-port ("portrait first").
    There each photo that R-min turns is first cropped, in its upright frame, to an upright portrait whose aspect is the inverse of
    the photo's (full height H, width round(H * H / W), centred). Turned by R-min's quarter turn it is then a landscape frame of the
    photo's own aspect with sideways content, as a portrait shot is stored; turned upright it is the portrait. Returns a new list."""
    if setting != "R-port":
        return list(ps.photos)
    a = setting_turns(ps, setting, seed)
    out = list(ps.photos)
    for i in np.flatnonzero(a != ps.upright):
        up = rotate_cw(ps.photos[i], int(ps.upright[i]))
        w, h = up.size
        assert w > h, f"R-port needs landscape photos: {ps.ds}/{ps.scene} photo {i} is {w}x{h} upright"
        cw = round(h * h / w)
        x0 = (w - cw) // 2
        out[i] = rotate_cw(up.crop((x0, 0, x0 + cw, h)), (4 - int(ps.upright[i])) % 4)   # back in the dataset frame
    return out


def oracle_turns(ps, a):
    """c that makes every photo with a defined roll upright; photos without one go back to their dataset orientation."""
    return np.where(ps.clear, (4 - (ps.s + a) % 4) % 4, (4 - a) % 4)


def is_upright(ps, net):
    return ((ps.s + np.asarray(net)) % 4 == 0) & ps.clear


def run_list(settings=None):
    """(dataset, scene, set, setting, seed) of every run, optionally only the given settings. Settings outside STUDY["settings"]
    (R-port, used only by the check that names it) run on the synthetic scenes after the study's own."""
    keep = set(settings or STUDY["settings"])
    order = list(STUDY["settings"]) + [st for st in (settings or []) if st not in STUDY["settings"]]
    out = []
    for ds, scenes in STUDY["scenes"].items():
        for sc in scenes:
            for st in order:
                if st == "R-nat":
                    continue
                for sd in ([None] if st == "R0" else STUDY["seeds"]):
                    out.append((ds, sc, 0, st, sd))
    for sc in STUDY["own_rotated"]:
        out.append(("eth3d", sc, 0, "R0", None))
        for ph in STUDY["own_sets"]:
            out.append(("eth3d", sc, ph, "R-nat", None))
    return [r for r in out if r[3] in keep]


def run_id(ds, scene, phase, setting, seed):
    return f"{ds}/{scene}@{phase}|{setting}|s{'-' if seed is None else seed}"
