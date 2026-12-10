"""Pose accuracy as in VGGT / PoseDiffusion: over all photo pairs, the relative rotation error (RRE) and the relative translation-
direction error (RTE, sign-free: min(e, 180 - e)); AUC@30 = mean of the cumulative histogram of max(RRE, RTE) over 1-degree bins
from 0 to 30. Plus the means and cluster-bootstrap intervals used by the tables, and the readers of the result rows."""
import json
import os.path as osp
from collections import defaultdict

import numpy as np


def _ang(R):
    return np.degrees(np.arccos(np.clip((np.trace(R, axis1=-2, axis2=-1) - 1) / 2, -1, 1)))


def rel(R, C):
    """Relative rotations R_j R_i^T and translations of all pairs i < j, from world-to-camera R and camera centres C."""
    R, C = np.asarray(R), np.asarray(C)
    t = -np.einsum("nij,nj->ni", R, C)
    i, j = np.triu_indices(len(R), 1)
    Rij = np.einsum("nab,ncb->nac", R[j], R[i])
    tij = t[j] - np.einsum("nab,nb->na", Rij, t[i])
    return Rij, tij


def pair_errors(R, C, R_gt, C_gt):
    """max(RRE, RTE) in degrees for every photo pair i < j (np.triu_indices order)."""
    Rp, tp = rel(R, C)
    Rg, tg = rel(R_gt, C_gt)
    rre = _ang(np.einsum("nba,nbc->nac", Rp, Rg))
    cos = np.einsum("na,na->n", tp, tg) / (np.linalg.norm(tp, axis=1) * np.linalg.norm(tg, axis=1) + 1e-12)
    rte = np.degrees(np.arccos(np.clip(cos, -1, 1)))
    return np.maximum(rre, np.minimum(rte, 180 - rte))


def auc30(err):
    hist, _ = np.histogram(err, bins=np.arange(31))
    return float(np.mean(np.cumsum(hist / len(err))))


def row_auc(r):
    return auc30(pair_errors(r["R"], r["C"], r["R_gt"], r["C_gt"]))


def load_rows(path):
    """Rows of a result file (first row per (config, method)), each with its AUC@30 and its cluster (the scene)."""
    rows, seen = [], set()
    if not osp.exists(path):
        return rows
    for ln in open(path):
        r = json.loads(ln)
        k = (r["config"], r["method"])
        if k in seen:
            continue
        seen.add(k)
        r["auc30"] = row_auc(r)
        r["cluster"] = r["dataset"] + "/" + r["seq"]          # the scene: seeds and ETH3D's three sets of a scene form one cluster
        rows.append(r)
    return rows


def table(rows):
    return {(r["method"], r["config"]): r for r in rows}


def configs_by_setting(tab):
    d = defaultdict(set)
    for (_, cid), r in tab.items():
        d[r["regime"]].add(cid)
    return {k: sorted(v) for k, v in d.items()}


def mean_of(tab, m, configs, key="auc30"):
    v = [tab[(m, cid)][key] for cid in configs if (m, cid) in tab]
    return float(np.mean(v)) if v else float("nan"), len(v)


def paired(tab, m1, m0, configs, key="auc30"):
    """Per-run differences m1 - m0 over runs where both rows exist; returns (differences, clusters)."""
    d, c = [], []
    for cid in configs:
        if (m1, cid) in tab and (m0, cid) in tab:
            d.append(tab[(m1, cid)][key] - tab[(m0, cid)][key])
            c.append(tab[(m1, cid)]["cluster"])
    return d, c


def cluster_mean(vals, clusters):
    d = defaultdict(list)
    for v, c in zip(vals, clusters):
        d[c].append(v)
    return np.array([np.mean(v) for v in d.values()]), list(d.keys())


def boot_ci(vals, clusters, n=10000, seed=0):
    """Mean of the cluster means and its 95 % cluster-bootstrap interval."""
    cm, _ = cluster_mean(vals, clusters)
    rng = np.random.default_rng(seed)
    m = cm[rng.integers(0, len(cm), (n, len(cm)))].mean(1)
    return float(np.mean(cm)), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))
