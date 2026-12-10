"""Camera poses of one model on every run. GPU.

--check main   (default) the photos as the setting gives them (B0), all turned upright (B1), and turned by each fix (fixes.json)
--check conf   upright sets (R0) turned as a whole by 0, 1, 2 and 3 quarter turns, to see which turn the model is most confident in
--check fp32   B0 and B1 in full precision (VGGT, pi3, MapAnything)
--check shift  B0 and B1 with every photo moved by one pixel on its canvas
--check portrait  B0 and B1 of the portrait-first setting R-port (rotbench.sets.setting_photos)
Every photo is placed on the model's square white canvas (rotbench.canvas); a turned photo is the exact rotation of its canvas.
Predicted cameras of turned photos are turned back by the known rotation before scoring (rotbench.geometry.map_back).
Rows go to <out>/rows/<model>[_<check>].jsonl, one per (run, method); resumable (written rows are skipped).
Usage: python run_models.py --model vggt [--check main] [--limit N] [--yield-gpu]
Exit codes: 0 done, 3 another GPU process appeared (--yield-gpu).
"""
import argparse
import json
import os.path as osp
import sys
import time

import numpy as np
import torch

from rotbench import gpu
from rotbench import models as M
from rotbench.canvas import Canvases
from rotbench.config import STUDY, out_path
from rotbench.geometry import map_back
from rotbench.sets import PhotoSet, is_upright, oracle_turns, run_id, run_list, setting_photos, setting_turns


def done_rows(path):
    done = set()
    if osp.exists(path):
        for ln in open(path):
            try:
                r = json.loads(ln)
                done.add((r["config"], r["method"]))
            except Exception:
                pass
    return done


def open_rows(path):
    """Append handle for a rows file; a last line cut off by an interruption is dropped first, so resuming cannot corrupt a row."""
    if osp.exists(path):
        with open(path, "rb+") as fh:
            data = fh.read()
            if data and not data.endswith(b"\n"):
                fh.truncate(data.rfind(b"\n") + 1)
    return open(path, "a")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=STUDY["models"])
    ap.add_argument("--check", default="main", choices=["main"] + list(STUDY["checks"]))
    ap.add_argument("--limit", type=int, default=0, help="first N runs only (smoke test)")
    ap.add_argument("--yield-gpu", action="store_true", help="exit 3 when another process starts using the GPU")
    a = ap.parse_args()
    if a.check == "main":
        runs, fp32, shift = run_list(), False, 0
        fixes = json.load(open(out_path("fixes.json")))
    else:
        spec = STUDY["checks"][a.check]
        assert a.model in spec["models"], f"--check {a.check} is not defined for {a.model}"
        runs, fp32, shift = run_list(spec["settings"]), a.check == "fp32", spec.get("pixels", 0) if a.check == "shift" else 0
    runs = runs[:a.limit or None]
    path = out_path("rows", f"{a.model}{'' if a.check == 'main' else '_' + a.check}.jsonl")
    fout = open_rows(path)
    done = done_rows(path)
    model, ps_cache, n_rows, t_start = None, {}, 0, time.time()
    methods = [f"all{g}" for g in range(4)] if a.check == "conf" else ["B0", "B1"] + (STUDY["fixes"] if a.check == "main" else [])
    for ds, sc, ph, st, sd in runs:
        rid = run_id(ds, sc, ph, st, sd)
        if all((rid, m) in done for m in methods):            # finished runs are skipped before any photo is loaded
            continue
        if (ds, sc, ph) not in ps_cache:
            ps_cache.clear()
            ps_cache[ds, sc, ph] = PhotoSet(ds, sc, ph)
        ps = ps_cache[ds, sc, ph]
        a_turn = setting_turns(ps, st, sd)
        if a.check == "conf":
            todo = [(f"all{g}", np.full(ps.n, g)) for g in range(4)]
        else:
            todo = [("B0", np.zeros(ps.n, int)), ("B1", oracle_turns(ps, a_turn))]
            if a.check == "main":
                todo += [(fx, (4 - np.array(fixes[rid][fx]["s_hat"], int)) % 4) for fx in STUDY["fixes"]]
        todo = [(m, c) for m, c in todo if (rid, m) not in done]
        if not todo:
            continue
        if a.yield_gpu and gpu.busy_by_others():
            fout.close()
            print(f"[{a.model}] another GPU process appeared; yielding before {rid}", flush=True)
            sys.exit(3)
        if model is None:
            model = M.load(a.model)
        canv = Canvases(ps, STUDY["canvas_side"][a.model], shift, setting_photos(ps, st, sd))
        passes = {}                                         # one forward pass per distinct input (methods often agree)
        meta = dict(config=rid, dataset=ds, seq=sc, phase=ph, regime=st, seed=sd, backbone=a.model, stored=a_turn.tolist(),
                    s_gt=ps.s.tolist(), precision="fp32" if fp32 else "default", shift=shift)
        t0 = time.time()
        for m, c in todo:
            c = np.asarray(c, int)
            net = (a_turn + c) % 4
            key = tuple(net.tolist())
            if key not in passes:
                x, v = canv.batch(net)
                t1 = time.time()
                R, C, conf = model.forward(x, fp32=fp32)
                torch.cuda.synchronize()
                pc = M.photo_confidence(conf, v)
                passes[key] = dict(R=np.asarray(R, float), C=np.asarray(C, float), photo_conf=pc, secs=time.time() - t1)
                del conf
                torch.cuda.empty_cache()
            e = passes[key]
            up = is_upright(ps, net)
            r = dict(meta, method=m, turns=c.tolist(), net=net.tolist(), upright=up.astype(int).tolist(),
                     clear=ps.clear.astype(int).tolist(), n_up=int(up.sum()), n_clear=int(ps.clear.sum()), passes=1,
                     secs=round(float(e["secs"]), 3), conf=float(np.mean(e["photo_conf"])),
                     photo_conf=np.round(e["photo_conf"], 6).tolist(),
                     R=np.round(map_back(e["R"], net), 6).tolist(), C=np.round(e["C"], 6).tolist(),
                     R_gt=np.round(ps.R_gt, 6).tolist(), C_gt=np.round(ps.C_gt, 6).tolist())
            fout.write(json.dumps(r) + "\n")
            n_rows += 1
        fout.flush()
        print(f"[{a.model}:{a.check}] {rid}: {len(todo)} rows, {len(passes)} passes, {time.time() - t0:.0f}s", flush=True)
    fout.close()
    print(f"MODELS_DONE model={a.model} check={a.check} rows={n_rows} {time.time() - t_start:.0f}s", flush=True)


if __name__ == "__main__":
    main()
