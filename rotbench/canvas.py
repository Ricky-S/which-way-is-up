"""The square canvas: every photo is resized so that its long side fills a square of the model's input size and the rest is padded
white. The canvas of a rotated photo is the exact rotation of the upright photo's canvas, so rotating a photo changes the direction its
content faces and nothing else."""
import numpy as np
import torch
from PIL import Image

from .geometry import rot_cw

WHITE = (255, 255, 255)


def letterbox(im, side, shift=0):
    """Canvas (uint8 side x side x 3) and valid-pixel mask. shift moves the photo by that many pixels along its padded axis (the
    one-pixel check)."""
    w, h = im.size
    s = side / max(w, h)
    nw, nh = max(1, round(w * s)), max(1, round(h * s))
    can = Image.new("RGB", (side, side), WHITE)
    x0, y0 = (side - nw) // 2, (side - nh) // 2
    if shift:
        if nh < side:
            y0 += shift
        else:
            x0 += shift
        assert 0 <= x0 and x0 + nw <= side and 0 <= y0 and y0 + nh <= side, "no padding to shift the photo into"
    can.paste(im.convert("RGB").resize((nw, nh), Image.Resampling.BICUBIC), (x0, y0))
    valid = np.zeros((side, side), bool)
    valid[y0:y0 + nh, x0:x0 + nw] = True
    return np.asarray(can), valid


class Canvases:
    """The canvases of a set's dataset photos (or of the given photos, rotbench.sets.setting_photos); batch(net) turns photo i by
    net[i] and returns (N,3,S,S) in [0,1] and the masks."""

    def __init__(self, ps, side, shift=0, photos=None):
        out = [letterbox(im, side, shift) for im in (ps.photos if photos is None else photos)]
        self.img = [o[0] for o in out]
        self.valid = [o[1] for o in out]

    def batch(self, net):
        x = np.stack([rot_cw(im, k) for im, k in zip(self.img, net)])
        v = np.stack([rot_cw(m, k) for m, k in zip(self.valid, net)])
        return torch.from_numpy(np.ascontiguousarray(x)).permute(0, 3, 1, 2).float() / 255.0, torch.from_numpy(np.ascontiguousarray(v))
