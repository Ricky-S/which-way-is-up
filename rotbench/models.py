"""The five models, unchanged and for inference only: loading the released weights, and one forward pass on a batch of canvases.

forward(x, fp32=False) takes canvases (N,3,S,S) in [0,1] and returns the predicted world-to-camera rotations R (N,3,3), camera
centres C (N,3) and the per-pixel confidence (N,H,W). By default every model runs at the precision of its released inference code;
fp32=True runs VGGT, pi3 and MapAnything in full precision (VGGT-Omega and Depth Anything 3 fix their precision inside their code).
"""
import functools
import glob
import os
import os.path as osp

import numpy as np
import torch
from PIL import Image

from .config import REVISIONS, add_repo


def w2c_from_extr(extr):
    return extr[:, :3, :3], np.stack([-e[:3, :3].T @ e[:3, 3] for e in extr])


class VGGT:
    def __init__(self):
        add_repo("vggt")
        from vggt.models.vggt import VGGT as Net
        repo, rev = REVISIONS["vggt"]
        self.m = Net.from_pretrained(repo, revision=rev).cuda().eval()
        self.m.point_head = None          # not needed for cameras; with 12 photos its full-precision head does not fit in 12 GB
        self.m.track_head = None
        # same numbers, less memory: the depth head (which gives the confidence) processes 2 photos at a time instead of 8
        self.m.depth_head.forward = functools.partial(self.m.depth_head.forward, frames_chunk_size=2)

    def forward(self, x, fp32=False):
        from vggt.utils.pose_enc import pose_encoding_to_extri_intri
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=not fp32):
            pred = self.m(x.cuda())
        extr, _ = pose_encoding_to_extri_intri(pred["pose_enc"], x.shape[-2:])
        R, C = w2c_from_extr(extr[0].float().cpu().numpy())
        return R, C, pred["depth_conf"][0]


class Omega:
    def __init__(self):
        add_repo("vggt_omega")
        from huggingface_hub import hf_hub_download
        from vggt_omega.models.vggt_omega import VGGTOmega
        repo, rev = REVISIONS["omega"]
        m = VGGTOmega().eval()
        path = hf_hub_download(repo, "vggt_omega_1b_416_reproduce.pt", revision=rev)     # the authors' 416-pixel benchmarking checkpoint
        missing, unexpected = m.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=False)
        assert not missing and not unexpected, (len(missing), len(unexpected))
        self.m = m.cuda()

    def forward(self, x, fp32=False):
        assert not fp32, "VGGT-Omega sets its precision inside its own code"
        from vggt_omega.utils.pose_enc import encoding_to_camera
        with torch.no_grad():
            pred = self.m(x.cuda())
        extr, _ = encoding_to_camera(pred["pose_enc"], x.shape[-2:])
        R, C = w2c_from_extr(extr[0].float().cpu().numpy())
        return R, C, pred["depth_conf"][0]


class Pi3:
    def __init__(self):
        add_repo("pi3")
        from pi3.models.pi3 import Pi3 as Net
        repo, rev = REVISIONS["pi3"]
        self.m = Net.from_pretrained(repo, revision=rev).cuda().eval()

    def forward(self, x, fp32=False):
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=not fp32):
            res = self.m(x[None].cuda())
        c2w = res["camera_poses"][0].float().cpu().numpy()
        return np.transpose(c2w[:, :3, :3], (0, 2, 1)), c2w[:, :3, 3], torch.sigmoid(res["conf"][0, ..., 0].float())

    def own_loader(self, photos, tmp):
        """pi3's released loader, as a user would call it: the photos saved as PNG files and read back by load_images_as_tensor
        (which resizes every photo to the shape of the first one)."""
        from pi3.utils.basic import load_images_as_tensor
        os.makedirs(tmp, exist_ok=True)
        for f in glob.glob(osp.join(tmp, "*.png")):
            os.remove(f)
        for k, im in enumerate(photos):
            im.save(osp.join(tmp, f"{k:02d}.png"), compress_level=1)
        return load_images_as_tensor(tmp, PIXEL_LIMIT=255000, verbose=False)


class DA3:
    def __init__(self):
        add_repo("da3", "src")
        from depth_anything_3.api import DepthAnything3
        repo, rev = REVISIONS["da3"]
        self.m = DepthAnything3.from_pretrained(repo, revision=rev).to(device=torch.device("cuda"))

    def forward(self, x, fp32=False):
        assert not fp32, "Depth Anything 3 sets its precision inside its own code"
        ims = [Image.fromarray(a) for a in (x.numpy().transpose(0, 2, 3, 1) * 255).round().astype(np.uint8)]
        pred = self.m.inference(ims, process_res=int(max(x.shape[-2:])), process_res_method="upper_bound_resize")
        R, C = w2c_from_extr(np.asarray(pred.extrinsics))
        return R, C, torch.from_numpy(np.asarray(pred.conf)).float()


class MapAnything:
    def __init__(self):
        from mapanything.models import MapAnything as Net
        repo, rev = REVISIONS["mapany"]
        self.m = Net.from_pretrained(repo, revision=rev).cuda().eval()
        self.norm_type = self.m.encoder.data_norm_type

    def views(self, x):
        from uniception.models.encoders.image_normalizations import IMAGE_NORMALIZATION_DICT
        nrm = IMAGE_NORMALIZATION_DICT[self.norm_type]
        mean, std = torch.tensor(nrm.mean).view(1, 3, 1, 1), torch.tensor(nrm.std).view(1, 3, 1, 1)
        H, W = x.shape[-2:]
        return [{"img": (x[i:i + 1] - mean) / std, "true_shape": np.array([[H, W]]), "idx": i, "instance": str(i),
                 "data_norm_type": [self.norm_type]} for i in range(x.shape[0])]

    def forward(self, x, fp32=False):
        with torch.no_grad():
            preds = self.m.infer(self.views(x), memory_efficient_inference=True, use_amp=not fp32, amp_dtype="bf16",
                                 apply_mask=False, mask_edges=False, apply_confidence_mask=False)
        c2w = np.stack([p["camera_poses"][0].float().cpu().numpy() for p in preds])
        conf = torch.stack([p["conf"][0].float() for p in preds])
        return np.transpose(c2w[:, :3, :3], (0, 2, 1)), c2w[:, :3, 3], conf


MODELS = {"vggt": VGGT, "omega": Omega, "pi3": Pi3, "da3": DA3, "mapany": MapAnything}


def load(name):
    return MODELS[name]()


def photo_confidence(conf, valid):
    """Mean confidence of each photo over its valid (non-padding) pixels. conf: (N,H,W) tensor; valid: (N,S,S) bool tensor."""
    conf = conf.float()
    if tuple(conf.shape[-2:]) != tuple(valid.shape[-2:]):
        valid = torch.nn.functional.interpolate(valid[:, None].float(), size=conf.shape[-2:], mode="nearest")[:, 0] > 0.5
    v = valid.to(conf.device).float()
    return ((conf * v).sum((1, 2)) / v.sum((1, 2))).cpu().numpy().astype(float)
