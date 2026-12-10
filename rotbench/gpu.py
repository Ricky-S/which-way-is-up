"""Sharing the GPU politely: the run scripts can step aside when another process starts using it."""
import os


def busy_by_others():
    """True if a compute process other than this one holds the GPU."""
    try:
        out = os.popen("nvidia-smi --query-compute-apps=pid --format=csv,noheader").read().split()
    except Exception:
        return False
    return any(int(p) != os.getpid() for p in out if p.strip().isdigit())
