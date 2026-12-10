"""Paths (config/paths.yaml), the study design (config/study.yaml) and the pinned model weights."""
import os
import os.path as osp
import sys

import yaml

CODE = osp.dirname(osp.dirname(osp.abspath(__file__)))

# weights come from the local Hugging Face cache, pinned to the snapshots the study used (README: download step)
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

REVISIONS = {"vggt": ("facebook/VGGT-1B", "860abec7937da0a4c03c41d3c269c366e82abdf9"),
             "omega": ("facebook/VGGT-Omega", "1041e80fc0e911235d3426b0a3d9a81075111a53"),
             "pi3": ("yyfz233/Pi3", "ae722e7039287d0c8fde9f11f197f804f44b510c"),
             "da3": ("depth-anything/DA3-LARGE-1.1", "0e109ae307c5982f319a67cf6f9f99ccdc0ec97c"),
             "mapany": ("facebook/map-anything", "a1d87e9086706fb9974f3be5a3e3a0ca5401c5aa"),
             "g3t": ("thatbrguy/g3t", "c55e91a04f1cbbad67359072536351201fd19e8b")}


def _load(name):
    with open(osp.join(CODE, "config", f"{name}.yaml")) as fh:
        return yaml.safe_load(fh)


PATHS = _load("paths")
PATHS["out"] = os.environ.get("ROTBENCH_OUT", PATHS["out"])     # e.g. a separate folder for a smoke test
STUDY = _load("study")


def out_path(*parts):
    """A path inside the output folder; its parent folder is created."""
    p = osp.join(PATHS["out"], *parts)
    os.makedirs(osp.dirname(p), exist_ok=True)
    return p


def add_repo(name, sub=""):
    """Put a model repository (config/paths.yaml) first on the import path."""
    p = osp.join(PATHS["repos"][name], sub)
    if p in sys.path:
        sys.path.remove(p)
    sys.path.insert(0, p)
