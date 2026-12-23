"""Loader data rekaman webcam sendiri (ml/data/live/{letter|word|idle}/<label>/take_N.npy, tiap file [T,150])."""
import os
import re
import numpy as np

LIVE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "live")


def load_live(root: str = LIVE_DIR):
    out = {"letter": [], "word": [], "idle": []}
    for kind in out:
        kdir = os.path.join(root, kind)
        if not os.path.isdir(kdir):
            continue
        for label in sorted(os.listdir(kdir)):
            ldir = os.path.join(kdir, label)
            if not os.path.isdir(ldir):
                continue
            for fn in sorted(os.listdir(ldir)):
                m = re.match(r"take_(\d+)\.npy$", fn)
                if not m:
                    continue
                arr = np.load(os.path.join(ldir, fn)).astype(np.float32)
                if arr.ndim == 2 and arr.shape[1] == 150 and len(arr) > 0:
                    out[kind].append((label, int(m.group(1)), arr))
    return out


def letter_frames(arr: np.ndarray, max_frames: int = 16) -> np.ndarray:
    """Ambil frame tangan stabil dari rekaman huruf (buang 15% awal/akhir saat transisi)."""
    has = (arr[:, 126] > 0.5) | (arr[:, 127] > 0.5)
    fr = arr[has]
    if len(fr) < 6:
        return fr[:, :128]
    cut = int(len(fr) * 0.15)
    fr = fr[cut: len(fr) - cut] if len(fr) - 2 * cut >= 4 else fr
    idx = np.linspace(0, len(fr) - 1, min(max_frames, len(fr))).astype(int)
    return fr[idx][:, :128]


def idle_frames(arr: np.ndarray, step: int = 2) -> np.ndarray:
    has = (arr[:, 126] > 0.5) | (arr[:, 127] > 0.5)
    return arr[has][::step][:, :128]
