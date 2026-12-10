"""Pose accuracy (AUC@30) of every model, from the camera rows that run_models.py writes. CPU.
For each setting: all photos upright (B1), the photos as the setting gives them (B0), the accuracy lost (B1 - B0, with a 95 %
bootstrap interval over scenes), and the photos turned by each fix.
Usage: python evaluate.py
"""
import numpy as np

from rotbench.config import STUDY, out_path
from rotbench.metrics import boot_ci, load_rows, mean_of, paired, table
from rotbench.sets import run_id, run_list

FIXES = {"clf_dio_tta": "classifier A", "clf_co_tta": "classifier B", "g3t": "G3T"}
SETTINGS = {"R-min": "3 of 12 photos sideways", "R-nat": "ETH3D's own sideways photos", "R-port": "portrait first"}


def report(model, check, setting):
    ids = {run_id(*r) for r in run_list([setting])}
    rows = [r for r in load_rows(out_path("rows", f"{model}{'_' + check if check else ''}.jsonl")) if r["config"] in ids]
    if not rows:
        return
    tab = table(rows)
    runs = sorted({r["config"] for r in rows})
    up, n = mean_of(tab, "B1", runs)
    st, _ = mean_of(tab, "B0", runs)
    loss, lo, hi = boot_ci(*paired(tab, "B1", "B0", runs))
    fixes = "".join(f"  {name} {mean_of(tab, fx, runs)[0]:.2f}" for fx, name in FIXES.items() if (fx, runs[0]) in tab)
    print(f"{model:7s} {SETTINGS[setting]:28s} runs {n:3d}  upright {up:.2f}  as given {st:.2f}  "
          f"lost {loss:.2f} [{lo:.2f}, {hi:.2f}]{fixes}")


def main():
    for setting, check in (("R-min", None), ("R-nat", None), ("R-port", "portrait")):
        for model in STUDY["models"]:
            report(model, check, setting)
        print()


if __name__ == "__main__":
    np.set_printoptions(precision=3)
    main()
