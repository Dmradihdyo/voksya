"""Ekstraksi fitur geometri telapak tangan L/R (44 fitur tambahan, scale-invariant).
Identik 100% dengan implementasi JS di UI/sign-detector.js.
"""
import numpy as np

PALM_FEAT_PER_HAND = 22
PALM_FEAT_TOTAL = PALM_FEAT_PER_HAND * 2  # 44


def _dist(pts: np.ndarray, a: int, b: int) -> float:
    return float(np.linalg.norm(pts[a] - pts[b]))


def compute_hand_geom(flat_63: np.ndarray, flag: float) -> np.ndarray:
    """22 fitur geometri dari 21 landmark tangan yang sudah dinormalisasi."""
    out = np.zeros(PALM_FEAT_PER_HAND, dtype=np.float32)
    if flag < 0.5:
        return out
    pts = flat_63.reshape(21, 3)

    # 5 jarak ujung jari ke pergelangan (wrist=0)
    tips = [4, 8, 12, 16, 20]
    for i, t in enumerate(tips):
        out[i] = _dist(pts, t, 0)

    # 5 jarak ujung jari ke pangkal jari (curl/extension)
    curls = [(4, 2), (8, 5), (12, 9), (16, 13), (20, 17)]
    for i, (a, b) in enumerate(curls):
        out[5 + i] = _dist(pts, a, b)

    # 4 jarak antar ujung jari bersebelahan
    adj = [(4, 8), (8, 12), (12, 16), (16, 20)]
    for i, (a, b) in enumerate(adj):
        out[10 + i] = _dist(pts, a, b)

    # 3 jarak ibu jari ke ujung jari tengah, manis, kelingking
    thumb_other = [(4, 12), (4, 16), (4, 20)]
    for i, (a, b) in enumerate(thumb_other):
        out[14 + i] = _dist(pts, a, b)

    # 1 lebar bentangan telunjuk-kelingking
    out[17] = _dist(pts, 8, 20)

    # 3 normal vektor telapak tangan (arah hadap telapak)
    v1 = pts[5] - pts[0]
    v2 = pts[17] - pts[0]
    n = np.cross(v1, v2)
    n_len = float(np.linalg.norm(n))
    if n_len > 1e-6:
        out[18:21] = n / n_len

    # 1 rata-rata keterbukaan tangan
    out[21] = float(np.mean(out[0:5]))
    return out


def canonicalize_single_hand_128(feat_128: np.ndarray) -> np.ndarray:
    """Jika hanya 1 tangan (kiri saja) yang terdeteksi, cerminkan ke slot kanan agar kiri == kanan 100% identik."""
    out = feat_128.copy()
    if out[126] > 0.5 and out[127] < 0.5:
        lh = out[0:63].reshape(21, 3).copy()
        lh[:, 0] *= -1.0
        out[63:126] = lh.reshape(-1)
        out[0:63] = 0.0
        out[126] = 0.0
        out[127] = 1.0
    return out


def canonicalize_single_hand_batch_128(X: np.ndarray) -> np.ndarray:
    out = X.copy()
    only_l = (out[:, 126] > 0.5) & (out[:, 127] < 0.5)
    if np.any(only_l):
        lh = out[only_l, 0:63].reshape(-1, 21, 3).copy()
        lh[:, :, 0] *= -1.0
        out[only_l, 63:126] = lh.reshape(-1, 63)
        out[only_l, 0:63] = 0.0
        out[only_l, 126] = 0.0
        out[only_l, 127] = 1.0
    return out


def augment_with_palm_features_1d(feat_128: np.ndarray) -> np.ndarray:
    """1 frame [128] -> [172] (128 base + 22 L geom + 22 R geom)."""
    gl = compute_hand_geom(feat_128[0:63], float(feat_128[126]))
    gr = compute_hand_geom(feat_128[63:126], float(feat_128[127]))
    return np.concatenate([feat_128, gl, gr], axis=0).astype(np.float32)


def augment_with_palm_features_batch_2d(X: np.ndarray) -> np.ndarray:
    """Batch [N, 128] -> [N, 172]."""
    return np.stack([augment_with_palm_features_1d(X[i]) for i in range(len(X))], axis=0)


def augment_with_palm_features_seq(seq_in: np.ndarray) -> np.ndarray:
    """Sequence [T, 134/150] -> [T, 178/194] (+ 44 fitur geometri telapak L/R)."""
    T = seq_in.shape[0]
    extra = np.zeros((T, PALM_FEAT_TOTAL), dtype=np.float32)
    for t in range(T):
        extra[t, :22] = compute_hand_geom(seq_in[t, 0:63], float(seq_in[t, 126]))
        extra[t, 22:44] = compute_hand_geom(seq_in[t, 63:126], float(seq_in[t, 127]))
    return np.concatenate([seq_in, extra], axis=1).astype(np.float32)


def augment_with_palm_features_batch_3d(X: np.ndarray) -> np.ndarray:
    """Batch [N, T, 134] -> [N, T, 178]."""
    return np.stack([augment_with_palm_features_seq(X[i]) for i in range(len(X))], axis=0)
