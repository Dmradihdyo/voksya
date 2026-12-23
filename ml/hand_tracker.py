"""Temporal & Spatial L/R Hand Tracker (stabil, minim ghosting, responsif saat jari ditekuk)."""
import math
import numpy as np


class _Lm:
    __slots__ = ("x", "y", "z")

    def __init__(self, x: float, y: float, z: float):
        self.x = float(x)
        self.y = float(y)
        self.z = float(z)


def _palm_center_xy(hand_lm):
    # Gabungan wrist [0] & middle_mcp [9] agar tahan saat 2 pergelangan berdekatan
    return (
        (float(hand_lm[0].x) + float(hand_lm[9].x)) * 0.5,
        (float(hand_lm[0].y) + float(hand_lm[9].y)) * 0.5,
    )


def _arr_center_xy(arr: np.ndarray):
    return (
        (float(arr[0, 0]) + float(arr[9, 0])) * 0.5,
        (float(arr[0, 1]) + float(arr[9, 1])) * 0.5,
    )


def _dist2(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _is_plausible_hand(arr: np.ndarray) -> bool:
    """Filter halusinasi MediaPipe pada wajah/kacamata/background berdasarkan anatomi tangan."""
    w = arr[0]
    idx_mcp, mid_mcp, pnk_mcp = arr[5], arr[9], arr[17]
    palm_size = float(np.linalg.norm(mid_mcp[:2] - w[:2]))
    if palm_size < 0.032 or palm_size > 0.52:
        return False
    palm_width = float(np.linalg.norm(idx_mcp[:2] - pnk_mcp[:2]))
    if palm_width < 0.18 * palm_size or palm_width > 2.4 * palm_size:
        return False
    # Cek tidak ada jari yang melar ekstrem (seperti halusinasi ibu jari ke kacamata)
    tips = [4, 8, 12, 16, 20]
    for t in tips:
        if float(np.linalg.norm(arr[t, :2] - w[:2])) > 3.6 * palm_size:
            return False
    xs, ys = arr[:, 0], arr[:, 1]
    bw = float(np.max(xs) - np.min(xs))
    bh = float(np.max(ys) - np.min(ys))
    if bh < 0.04 or bw < 0.03:
        return False
    ratio = bw / max(1e-5, bh)
    if ratio < 0.22 or ratio > 4.2:
        return False
    return True


class HandTracker:
    """Menjaga konsistensi identitas L/R tanpa ghost/halusinasi wajah & responsif saat jari menekuk."""

    def __init__(
        self,
        max_hold_frames: int = 2,
        max_match_dist: float = 0.26,
        min_handedness_score: float = 0.65,
        filter_anatomy: bool = True,
    ):
        self.max_hold_frames = max_hold_frames
        self.max_match_dist = max_match_dist
        self.min_handedness_score = min_handedness_score
        self.filter_anatomy = filter_anatomy
        self.reset()

    def reset(self):
        self.prev_l = None  # np.ndarray (21, 3)
        self.prev_r = None  # np.ndarray (21, 3)
        self.miss_l = 999
        self.miss_r = 999

    @staticmethod
    def _to_arr(hand_lm) -> np.ndarray:
        return np.array([[pt.x, pt.y, pt.z] for pt in hand_lm], dtype=np.float32)

    @staticmethod
    def _to_lms(arr: np.ndarray):
        return [_Lm(arr[i, 0], arr[i, 1], arr[i, 2]) for i in range(21)]

    @staticmethod
    def _smooth(prev_arr: np.ndarray | None, curr_arr: np.ndarray) -> np.ndarray:
        if prev_arr is None:
            return curr_arr.copy()
        # Jika lompatan sangat besar (tangan baru muncul), langsung snap tanpa interpolasi aneh
        jump = float(np.linalg.norm(curr_arr[0, :2] - prev_arr[0, :2]))
        if jump > 0.18:
            return curr_arr.copy()
        # Jari lebih responsif agar bentuk tekukan tidak glitch/telat
        alpha_wrist = 0.78 if jump > 0.03 else 0.52
        alpha_finger = 0.82 if jump > 0.025 else 0.65
        out = np.empty_like(curr_arr)
        out[0] = alpha_wrist * curr_arr[0] + (1.0 - alpha_wrist) * prev_arr[0]
        out[1:] = alpha_finger * curr_arr[1:] + (1.0 - alpha_finger) * prev_arr[1:]
        return out.astype(np.float32)

    def update(self, hand_landmarks, handedness):
        """Return (lh_lm, rh_lm, is_held_l, is_held_r, any_fresh)."""
        dets = []
        if hand_landmarks:
            for idx, hlm in enumerate(hand_landmarks):
                if hlm is None or len(hlm) < 21:
                    continue
                if handedness and idx < len(handedness) and handedness[idx]:
                    cat = handedness[idx][0]
                    side = cat.category_name.lower()
                    score = float(getattr(cat, "score", 1.0))
                    if score < self.min_handedness_score:
                        continue
                else:
                    side = "right"
                arr = self._to_arr(hlm)
                if self.filter_anatomy and not _is_plausible_hand(arr):
                    continue
                dets.append((side, arr, _palm_center_xy(hlm)))

        raw_l, raw_r = None, None
        has_prev_l = self.prev_l is not None and self.miss_l <= self.max_hold_frames
        has_prev_r = self.prev_r is not None and self.miss_r <= self.max_hold_frames
        prev_cl = _arr_center_xy(self.prev_l) if has_prev_l else None
        prev_cr = _arr_center_xy(self.prev_r) if has_prev_r else None

        if len(dets) >= 2:
            d0, d1 = dets[0], dets[1]
            # Filter deteksi duplikat (MediaPipe kadang mengeluarkan 2 kotak bertumpuk pada 1 tangan)
            if _dist2(d0[2], d1[2]) < 0.045:
                dets = [d0]
            else:
                if has_prev_l and has_prev_r:
                    cost_keep = _dist2(d0[2], prev_cl) + _dist2(d1[2], prev_cr)
                    cost_swap = _dist2(d0[2], prev_cr) + _dist2(d1[2], prev_cl)
                    if cost_keep <= cost_swap:
                        raw_l, raw_r = d0[1], d1[1]
                    else:
                        raw_l, raw_r = d1[1], d0[1]
                elif d0[0] != d1[0]:
                    if d0[0] == "left":
                        raw_l, raw_r = d0[1], d1[1]
                    else:
                        raw_l, raw_r = d1[1], d0[1]
                else:
                    if d0[2][0] > d1[2][0]:
                        raw_l, raw_r = d0[1], d1[1]
                    else:
                        raw_l, raw_r = d1[1], d0[1]

        if len(dets) == 1:
            side, arr, cxy = dets[0]
            if has_prev_l and has_prev_r:
                dl = _dist2(cxy, prev_cl)
                dr = _dist2(cxy, prev_cr)
                if dl < dr and dl <= self.max_match_dist:
                    raw_l = arr
                elif dr <= self.max_match_dist:
                    raw_r = arr
                elif side == "left":
                    raw_l = arr
                else:
                    raw_r = arr
            elif has_prev_l and _dist2(cxy, prev_cl) <= self.max_match_dist:
                raw_l = arr
            elif has_prev_r and _dist2(cxy, prev_cr) <= self.max_match_dist:
                raw_r = arr
            elif side == "left":
                raw_l = arr
            else:
                raw_r = arr

        any_fresh = (raw_l is not None) or (raw_r is not None)
        held_l, held_r = False, False

        if raw_l is not None:
            self.prev_l = self._smooth(self.prev_l if has_prev_l else None, raw_l)
            self.miss_l = 0
        elif has_prev_l and self.miss_l < self.max_hold_frames and any_fresh:
            # Hanya hold singkat saat tangan LAIN masih terdeteksi (cegah ghost hand saat kamera kosong!)
            self.miss_l += 1
            held_l = True
        else:
            self.miss_l = 999
            self.prev_l = None

        if raw_r is not None:
            self.prev_r = self._smooth(self.prev_r if has_prev_r else None, raw_r)
            self.miss_r = 0
        elif has_prev_r and self.miss_r < self.max_hold_frames and any_fresh:
            self.miss_r += 1
            held_r = True
        else:
            self.miss_r = 999
            self.prev_r = None

        out_l = self._to_lms(self.prev_l) if self.prev_l is not None else None
        out_r = self._to_lms(self.prev_r) if self.prev_r is not None else None
        return out_l, out_r, held_l, held_r, any_fresh
