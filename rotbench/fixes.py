"""The fixes that decide per photo, before any 3D model runs: two single-image orientation classifiers and the gravity head of G3T.

Each returns s_hat, the estimated stored orientation of every input photo (clockwise quarter turns from upright); the fix then turns
photo i by (4 - s_hat[i]) % 4.

  clf_dio  classifier A: deep-image-orientation-detection v2 (MIT; EfficientNetV2-S; Resize(416,416) -> CenterCrop(384) -> ImageNet
           normalisation)
  clf_co   classifier B: check_orientation v0.0.3 (Apache-2.0; ResNeXt50-32x4d; cv2 linear resize to 224 x 224 -> ImageNet normalisation)
           Both are trained with label L = counter-clockwise quarter turns applied, so s_hat = (4 - L) % 4. The '_tta' variants classify
           the photo turned by each of the 4 quarter turns j and pick argmax_s sum_j log p_j((4 - (s + j)) % 4).
  g3t      G3T (arXiv 2605.27372; code @193ce19, weights thatbrguy/g3t), its released input form (black square, BICUBIC to 1024,
           bilinear to 518, bf16) on the whole set; per photo: camera-to-gravity rotation -> world up in the camera -> roll -> s_hat.
"""
import os.path as osp
import sys
import time

import numpy as np

from .config import PATHS, REVISIONS, add_repo
from .geometry import rotate_cw

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


class Classifiers:
    def __init__(self):
        import torch
        import torchvision
        from torchvision import transforms as T
        self.torch = torch
        d = PATHS["classifiers"]
        dio = torchvision.models.efficientnet_v2_s(weights=None)
        dio.classifier = torch.nn.Sequential(torch.nn.Dropout(p=0.3, inplace=True), torch.nn.Linear(1280, 4))
        sd = torch.load(osp.join(d, "orientation_model_v2_0.9882.pth"), map_location="cpu", weights_only=True)
        sd = sd.get("state_dict", sd) if isinstance(sd, dict) else sd
        sd = {k.replace("_orig_mod.", "").replace("module.", ""): v for k, v in sd.items()}
        dio.load_state_dict(sd, strict=True)
        self.dio = dio.cuda().eval()
        self.dio_tf = T.Compose([T.Resize((416, 416)), T.CenterCrop(384), T.ToTensor(), T.Normalize(MEAN, STD)])
        co = torchvision.models.resnext50_32x4d(weights=None, num_classes=4)
        ck = torch.load(osp.join(d, "2020-11-16_resnext50_32x4d.pth"), map_location="cpu", weights_only=False)
        sd = {k[len("model."):] if k.startswith("model.") else k: v for k, v in ck["state_dict"].items()}
        co.load_state_dict(sd, strict=True)
        self.co = co.cuda().eval()

    def _co_tensor(self, im):
        import cv2
        arr = cv2.resize(np.asarray(im.convert("RGB")), (224, 224), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
        arr = (arr - np.array(MEAN, np.float32)) / np.array(STD, np.float32)
        return self.torch.from_numpy(arr.transpose(2, 0, 1))

    def probs(self, ims):
        """Softmax over the trained labels L for a list of PIL images: dict(dio=(n,4), co=(n,4))."""
        torch = self.torch
        with torch.no_grad():
            x = torch.stack([self.dio_tf(im.convert("RGB")) for im in ims]).cuda()
            p_dio = torch.softmax(self.dio(x).float(), 1).cpu().numpy()
            x = torch.stack([self._co_tensor(im) for im in ims]).cuda()
            p_co = torch.softmax(self.co(x).float(), 1).cpu().numpy()
        return dict(dio=p_dio, co=p_co)

    def __call__(self, ims):
        """s_hat of every variant (clf_dio, clf_dio_tta, clf_co, clf_co_tta) for the input photos."""
        out, t0 = {}, time.time()
        P = [self.probs([rotate_cw(im, j) for im in ims]) for j in range(4)]       # P[j][name]: (n, 4) for the photos turned by j
        secs = (time.time() - t0) / 4
        for name in ("dio", "co"):
            p0 = P[0][name]
            out[f"clf_{name}"] = dict(s_hat=((4 - p0.argmax(1)) % 4).tolist(), secs=round(secs, 3), p=np.round(p0, 4).tolist())
            ll = np.zeros((len(ims), 4))
            for s in range(4):
                for j in range(4):
                    ll[:, s] += np.log(np.clip(P[j][name][:, (4 - (s + j)) % 4], 1e-9, 1))
            out[f"clf_{name}_tta"] = dict(s_hat=ll.argmax(1).tolist(), secs=round(4 * secs, 3))
        return out


class G3TGravity:
    def __init__(self):
        add_repo("g3t")                          # G3T ships its own `vggt` package: never import VGGT's in the same process
        import torch
        from vggt.models.g3t import G3T
        assert osp.abspath(sys.modules["vggt"].__path__[0]).startswith(osp.abspath(PATHS["repos"]["g3t"])), "wrong vggt package"
        self.torch = torch
        repo, rev = REVISIONS["g3t"]
        self.m = G3T.from_pretrained(repo, revision=rev).cuda().eval()
        self.m.point_head = None                 # gravity comes from the two camera heads alone
        self.m.depth_head = None

    def inputs(self, ims):
        """G3T's released loader: black square of the long side, photo pasted centred, BICUBIC to 1024; then bilinear to 518."""
        from PIL import Image
        torch = self.torch
        out = []
        for im in ims:
            im = im.convert("RGB")
            w, h = im.size
            m = max(w, h)
            sq = Image.new("RGB", (m, m), (0, 0, 0))
            sq.paste(im, ((m - w) // 2, (m - h) // 2))
            sq = sq.resize((1024, 1024), Image.Resampling.BICUBIC)
            out.append(torch.from_numpy(np.asarray(sq).copy()).permute(2, 0, 1).float() / 255.0)
        x = torch.stack(out)
        return torch.nn.functional.interpolate(x, size=(518, 518), mode="bilinear", align_corners=False)

    def __call__(self, ims):
        torch = self.torch
        from vggt.utils.pose_enc import pose_encoding_to_extri_intri
        x = self.inputs(ims).cuda()
        t0 = time.time()
        with torch.no_grad(), torch.amp.autocast("cuda", enabled=True, dtype=torch.bfloat16):
            pred = self.m(images=x[None])
        g2c, _ = pose_encoding_to_extri_intri(pred["local_pose_enc"], x.shape[-2:], pose_encoding_type="noT_quaR_FoV")
        g2c = g2c[0].float().cpu().numpy()
        torch.cuda.synchronize()
        secs = time.time() - t0
        up_c = -g2c[:, :3, :3][:, :, 1]          # the gravity frame's +y points down (like the camera's); up = -y
        theta = np.degrees(np.arctan2(up_c[:, 0], -up_c[:, 1]))
        s_hat = np.mod(np.round(theta / 90.0).astype(int), 4)
        del pred
        torch.cuda.empty_cache()
        return {"g3t": dict(s_hat=s_hat.tolist(), theta=np.round(theta, 1).tolist(), secs=round(secs, 3))}
