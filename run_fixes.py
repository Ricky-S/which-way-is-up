"""Per-photo decisions of the fixes (two classifiers, G3T's gravity head) for every run. GPU, about 20 minutes.

Each fix sees the run's input photos (the dataset photos turned by the setting) and returns s_hat for every photo. Resumable: runs
already in <out>/fixes.json are skipped. G3T ships its own `vggt` package, so classifiers and G3T run as separate calls.
Usage: python run_fixes.py --what clf|g3t [--limit N] [--yield-gpu]
Exit codes: 0 done, 3 another GPU process appeared (--yield-gpu).
"""
import argparse
import json
import os
import sys
import time

from rotbench import gpu
from rotbench.config import out_path
from rotbench.geometry import rotate_cw
from rotbench.sets import PhotoSet, run_id, run_list, setting_turns


def save(ext, path):
    with open(path + ".tmp", "w") as fh:
        json.dump(ext, fh)
    os.replace(path + ".tmp", path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--what", required=True, choices=["clf", "g3t"])
    ap.add_argument("--limit", type=int, default=0, help="first N runs only (smoke test)")
    ap.add_argument("--yield-gpu", action="store_true", help="exit 3 when another process starts using the GPU")
    a = ap.parse_args()
    path = out_path("fixes.json")
    ext = json.load(open(path)) if os.path.exists(path) else {}
    names = ["clf_dio", "clf_dio_tta", "clf_co", "clf_co_tta"] if a.what == "clf" else ["g3t"]
    runs = run_list()[:a.limit or None]
    est, ps_cache, n, t_start = None, {}, 0, time.time()
    for ds, sc, ph, st, sd in runs:
        rid = run_id(ds, sc, ph, st, sd)
        if all(x in ext.get(rid, {}) for x in names):
            continue
        if a.yield_gpu and gpu.busy_by_others():
            save(ext, path)
            print(f"[{a.what}] another GPU process appeared; yielding before {rid}", flush=True)
            sys.exit(3)
        if est is None:
            from rotbench.fixes import Classifiers, G3TGravity
            est = Classifiers() if a.what == "clf" else G3TGravity()
        if (ds, sc, ph) not in ps_cache:
            ps_cache.clear()
            ps_cache[ds, sc, ph] = PhotoSet(ds, sc, ph)
        ps = ps_cache[ds, sc, ph]
        a_turn = setting_turns(ps, st, sd)
        ext.setdefault(rid, {}).update(est([rotate_cw(im, int(k)) for im, k in zip(ps.photos, a_turn)]))
        n += 1
        if n % 10 == 0:
            save(ext, path)
        print(f"[{a.what}] {rid}", flush=True)
    save(ext, path)
    print(f"FIXES_DONE what={a.what} runs={n} {time.time() - t_start:.0f}s", flush=True)


if __name__ == "__main__":
    main()
