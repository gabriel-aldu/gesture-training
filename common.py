"""Config, clip loading and resampling shared by training and inference."""
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent
# Every frame has a slot per hand: 0 is the person's left hand, 1 the right one.
HANDS = ("left", "right")


def load_config(path):
    cfg = yaml.safe_load(Path(path).read_text())
    for key in ("data_dir", "output_dir"):
        cfg[key] = ROOT / cfg[key]  # absolute paths are kept as they are
    return cfg


def load_clip(path):
    """Returns landmarks (T, 2, 21, 3), valid (T, 2) and times (T,)."""
    with np.load(path) as clip:
        landmarks, valid, t = clip["landmarks"], clip["valid"].astype(bool), clip["t"]
    if landmarks.shape[1:] != (len(HANDS), 21, 3) or valid.shape != (len(t), len(HANDS)):
        raise ValueError(f"{path}: not a two-hand clip (landmarks {landmarks.shape}). "
                         "Record it again with collect.py.")
    return landmarks.astype(np.float32), valid, t


def resample(landmarks, valid, t, start, duration, seq_len):
    """Sample a recording at seq_len evenly spaced times, so that the camera frame rate
    does not matter. (T, 2, 21, 3) and (T, 2) -> (seq_len, 2, 21, 3) and (seq_len, 2).
    Frames where a hand was not seen are filled in by interpolation."""
    times = start + np.linspace(0.0, duration, seq_len)
    nearest = np.abs(times[:, None] - t[None]).argmin(axis=1)
    out_valid = valid[nearest].copy()
    out = np.zeros((seq_len,) + landmarks.shape[1:], np.float32)
    for hand in range(landmarks.shape[1]):
        seen = valid[:, hand]
        if seen.any():
            flat = landmarks[seen, hand].reshape(seen.sum(), -1)
            columns = [np.interp(times, t[seen], column) for column in flat.T]
            out[:, hand] = np.stack(columns, axis=1).reshape(seq_len, 21, 3)
    return out, out_valid
