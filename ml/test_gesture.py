r"""Uji Coba Mandiri Dual-Model Gesture View (Luar Web).
- Static Alphabet : UI/models/bisindo_alpha.onnx  ([1, 172] = 128 base + 44 L/R palm geom)
- Dynamic Words   : UI/models/bisindo_words.onnx  ([1, 30, 194] = 134 base + 16 body anchors + 44 palm geom)
Jalankan: .\ml\.venv\Scripts\python.exe ml\test_gesture.py
Tekan [M] untuk ganti mode (AUTO / ABJAD / KATA), [Q] untuk keluar.
"""
import json
import os
import time
import cv2
import numpy as np
import onnxruntime as ort
import mediapipe as mp
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision as mp_vision
from config import SEQ_LEN
from extract import normalize_landmarks_from_arrays, finalize_sequence, resample_sequence
from hand_tracker import HandTracker
from palm_features import (
    augment_with_palm_features_1d,
    augment_with_palm_features_seq,
    canonicalize_single_hand_128,
)

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),
]


def draw_corner_box(img, x1, y1, x2, y2, color, label):
    t = 18
    cv2.line(img, (x1, y1), (x1 + t, y1), color, 2)
    cv2.line(img, (x1, y1), (x1, y1 + t), color, 2)
    cv2.line(img, (x2, y1), (x2 - t, y1), color, 2)
    cv2.line(img, (x2, y1), (x2, y1 + t), color, 2)
    cv2.line(img, (x1, y2), (x1 + t, y2), color, 2)
    cv2.line(img, (x1, y2), (x1, y2 - t), color, 2)
    cv2.line(img, (x2, y2), (x2 - t, y2), color, 2)
    cv2.line(img, (x2, y2), (x2, y2 - t), color, 2)
    cv2.rectangle(img, (x1, y1 - 24), (x1 + 92, y1 - 2), (24, 26, 30), -1)
    cv2.putText(img, label, (x1 + 6, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)


def draw_hand_skeleton_mirrored(img, hand_lm, color, w, h):
    pts = [(int((1.0 - lm.x) * w), int(lm.y * h)) for lm in hand_lm]
    for a, b in HAND_CONNECTIONS:
        cv2.line(img, pts[a], pts[b], color, 2, cv2.LINE_AA)
    for x, y in pts:
        cv2.circle(img, (x, y), 3, (255, 255, 255), -1)
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    pad = 18
    return max(5, min(xs) - pad), max(30, min(ys) - pad), min(w - 5, max(xs) + pad), min(h - 5, max(ys) + pad)


def draw_body_anchors_mirrored(img, pose_lm, w, h):
    """Gambar titik jangkar tubuh (mata, mulut, bahu) agar pengguna bisa melihat deteksi tubuh aktif."""
    if pose_lm is None or len(pose_lm) < 13:
        return
    def p(lm):
        return (int((1.0 - lm.x) * w), int(lm.y * h))
    l_eye, r_eye = p(pose_lm[2]), p(pose_lm[5])
    l_m, r_m = p(pose_lm[9]), p(pose_lm[10])
    l_s, r_s = p(pose_lm[11]), p(pose_lm[12])
    mid_eye = ((l_eye[0] + r_eye[0]) // 2, (l_eye[1] + r_eye[1]) // 2)
    mid_m = ((l_m[0] + r_m[0]) // 2, (l_m[1] + r_m[1]) // 2)
    cv2.line(img, l_s, r_s, (100, 180, 220), 1, cv2.LINE_AA)
    for pt, col in [(l_s, (100, 180, 220)), (r_s, (100, 180, 220)), (mid_eye, (255, 220, 90)), (mid_m, (255, 130, 130))]:
        cv2.circle(img, pt, 4, col, -1)


def softmax(logits):
    e = np.exp(logits - np.max(logits))
    return e / np.sum(e)


def compute_motion_metrics(buf: list[np.ndarray]) -> tuple[float, float]:
    if len(buf) < 2:
        return 0.0, 0.0
    arr = finalize_sequence(np.stack(buf, axis=0))
    finger_diff = float(np.mean(np.abs(np.diff(arr[:, :126], axis=0))))
    wrist_span = float(np.max(np.ptp(arr[:, 128:134], axis=0)))
    return finger_diff, wrist_span


def top2_probs(probs: np.ndarray) -> tuple[int, float, float]:
    order = np.argsort(probs)[::-1]
    top_idx = int(order[0])
    p1 = float(probs[top_idx])
    p2 = float(probs[order[1]]) if len(order) > 1 else 0.0
    return top_idx, p1, p2


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    models_dir = os.path.join(base_dir, "..", "UI", "models")
    hand_model = os.path.join(base_dir, "hand_landmarker.task")
    holistic_model = os.path.join(base_dir, "holistic_landmarker.task")

    alpha_sess = ort.InferenceSession(os.path.join(models_dir, "bisindo_alpha.onnx"))
    word_sess = ort.InferenceSession(os.path.join(models_dir, "bisindo_words.onnx"))
    with open(os.path.join(models_dir, "alpha_labels.json"), "r", encoding="utf-8") as f:
        alpha_labels = json.load(f)
    with open(os.path.join(models_dir, "word_labels.json"), "r", encoding="utf-8") as f:
        word_labels = json.load(f)

    options = mp_vision.HandLandmarkerOptions(
        base_options=mp_tasks.BaseOptions(model_asset_path=hand_model),
        running_mode=mp_vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.52,
        min_hand_presence_confidence=0.48,
        min_tracking_confidence=0.35,
    )
    landmarker = mp_vision.HandLandmarker.create_from_options(options)
    pose_opts = mp_vision.HolisticLandmarkerOptions(
        base_options=mp_tasks.BaseOptions(model_asset_path=holistic_model),
        running_mode=mp_vision.RunningMode.VIDEO,
        min_pose_detection_confidence=0.35,
        min_pose_presence_confidence=0.35,
    )
    pose_landmarker = mp_vision.HolisticLandmarker.create_from_options(pose_opts)
    tracker = HandTracker(max_hold_frames=2, max_match_dist=0.26, min_handedness_score=0.65)

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 960)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 540)

    modes = ["AUTO", "ABJAD", "KATA"]
    mode_idx = 0
    frame_buffer = []
    last_hand_at = time.time()
    last_infer_at = 0.0
    last_pred = ""
    debounce_cnt = 0
    hand_streak = 0
    latched_label = ""
    fail_cnt = 0
    label_at = 0.0
    current_label = "MENUNGGU ISYARAT"
    current_conf = 0.0
    infer_ms = 0.0
    motion_val = 0.0
    prev_time = time.time()
    last_ts = 0
    fps = 0

    print("Dual-Model Gesture View aktif! Tekan [M] ganti mode (AUTO/ABJAD/KATA), [Q] untuk keluar.")

    try:
        while True:
            ret, raw_frame = cap.read()
            if not ret:
                break

            h, w, _ = raw_frame.shape
            rgb = cv2.cvtColor(raw_frame, cv2.COLOR_BGR2RGB)
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            ts_ms = max(last_ts + 1, int(time.perf_counter() * 1000))
            last_ts = ts_ms
            res = landmarker.detect_for_video(mp_img, ts_ms)
            pres = pose_landmarker.detect_for_video(mp_img, ts_ms)
            pose_lm = pres.pose_landmarks if pres.pose_landmarks and len(pres.pose_landmarks) >= 13 else None
            display = cv2.flip(raw_frame, 1)
            draw_body_anchors_mirrored(display, pose_lm, w, h)

            lh_lm, rh_lm, held_l, held_r, any_fresh = tracker.update(res.hand_landmarks, res.handedness)
            if lh_lm is not None and not held_l:
                x1, y1, x2, y2 = draw_hand_skeleton_mirrored(display, lh_lm, (130, 238, 196), w, h)
                draw_corner_box(display, x1, y1, x2, y2, (130, 238, 196), "L  TRACK")
            if rh_lm is not None and not held_r:
                x1, y1, x2, y2 = draw_hand_skeleton_mirrored(display, rh_lm, (250, 199, 168), w, h)
                draw_corner_box(display, x1, y1, x2, y2, (250, 199, 168), "R  TRACK")

            feat = normalize_landmarks_from_arrays(pose_lm, lh_lm, rh_lm)
            has_hands = any_fresh and (feat[126] == 1.0 or feat[127] == 1.0)
            now = time.time()

            if has_hands:
                last_hand_at = now
                hand_streak += 1
                frame_buffer.append(feat)
                if len(frame_buffer) > SEQ_LEN:
                    frame_buffer.pop(0)
            else:
                hand_streak = 0
                if now - last_hand_at > 0.45:
                    frame_buffer.clear()
                    last_pred = ""
                    debounce_cnt = 0
                    latched_label = ""
                    current_label = "DIAM / MENUNGGU ISYARAT"
                    current_conf = 0.0
                    motion_val = 0.0

            mode = modes[mode_idx]
            cadence = 0.08 if mode == "ABJAD" else 0.11
            if has_hands and hand_streak >= 3 and now - last_infer_at >= cadence:
                last_infer_at = now
                _fd, wrist_span = compute_motion_metrics(frame_buffer)
                motion_val = wrist_span

                t0 = time.perf_counter()
                chosen_lbl = "diam"
                chosen_conf = 0.0
                chosen_tag = ""
                chosen_k = 3
                passed = False

                # 1) Evaluasi KATA (pada mode KATA atau AUTO) — model kata sudah dilatih menolak abjad statis & idle
                if mode in ("AUTO", "KATA") and len(frame_buffer) >= 12:
                    seq_30 = resample_sequence(frame_buffer, SEQ_LEN)
                    inp_w = np.expand_dims(augment_with_palm_features_seq(seq_30), axis=0).astype(np.float32)
                    probs_w = softmax(word_sess.run(None, {"input": inp_w})[0][0])
                    wi, wp1, wp2 = top2_probs(probs_w)
                    w_lbl = word_labels[wi]
                    if w_lbl != "diam" and wp1 >= 0.85 and (wp1 - wp2) >= 0.25:
                        chosen_lbl = w_lbl
                        chosen_conf = wp1
                        chosen_tag = "KATA"
                        chosen_k = 3
                        passed = True
                    elif mode == "KATA":
                        chosen_conf = wp1

                # 2) Jika bukan kata aktif, evaluasi ABJAD statis (pada mode ABJAD atau AUTO saat tangan tenang)
                if not passed and mode in ("AUTO", "ABJAD"):
                    recent = np.stack(frame_buffer[-6:], axis=0) if len(frame_buffer) >= 6 else None
                    if recent is not None:
                        f_move = float(np.mean(np.abs(np.diff(recent[:, :126], axis=0))))
                        w_move = float(np.max(np.ptp(recent[:, 128:134], axis=0)))
                        still_ok = f_move < 0.055 and w_move < 0.045
                    else:
                        still_ok = False
                    c_feat = canonicalize_single_hand_128(feat[:128])
                    inp_a = np.expand_dims(augment_with_palm_features_1d(c_feat), axis=0).astype(np.float32)
                    probs_a = softmax(alpha_sess.run(None, {"input": inp_a})[0][0])
                    ai, ap1, ap2 = top2_probs(probs_a)
                    a_lbl = alpha_labels[ai]
                    if still_ok and a_lbl != "diam" and ap1 >= 0.90 and (ap1 - ap2) >= 0.30:
                        chosen_lbl = a_lbl
                        chosen_conf = ap1
                        chosen_tag = "ABJAD"
                        chosen_k = 3
                        passed = True
                    else:
                        chosen_conf = ap1 if still_ok else 0.0

                infer_ms = (time.perf_counter() - t0) * 1000.0

                if passed:
                    fail_cnt = 0
                    key_pred = f"{chosen_tag}:{chosen_lbl}"
                    if key_pred == last_pred:
                        debounce_cnt += 1
                    else:
                        last_pred = key_pred
                        debounce_cnt = 1
                    if debounce_cnt >= chosen_k and key_pred != latched_label:
                        current_label = f"{chosen_lbl.replace('_', ' ').upper()} [{chosen_tag}]"
                        current_conf = chosen_conf
                        latched_label = key_pred
                        label_at = now
                else:
                    debounce_cnt = 0
                    fail_cnt += 1
                    if fail_cnt >= 4:
                        latched_label = ""
                    current_conf = chosen_conf

            # Label tidak boleh menggantung: hilang otomatis setelah 1.5 detik
            if current_label.endswith(("[ABJAD]", "[KATA]")) and now - label_at > 1.5:
                current_label = "MENUNGGU ISYARAT"
                current_conf = 0.0

            now_fps = time.time()
            if now_fps - prev_time > 0:
                fps = int(1.0 / (now_fps - prev_time))
            prev_time = now_fps

            cv2.rectangle(display, (16, 14), (275, 42), (24, 26, 30), -1)
            cv2.circle(display, (30, 28), 5, (88, 184, 130) if has_hands else (120, 120, 120), -1)
            cv2.putText(display, f"DUAL TRACK [{mode}]", (44, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (235, 235, 235), 1, cv2.LINE_AA)
            cv2.putText(display, f"{fps} FPS", (w - 86, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (210, 210, 210), 1, cv2.LINE_AA)

            cv2.rectangle(display, (0, h - 72), (w, h), (18, 19, 22), -1)
            cv2.putText(display, f"HASIL: {current_label}", (20, h - 38), cv2.FONT_HERSHEY_SIMPLEX, 0.70, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(display, f"BUF: {len(frame_buffer)}/{SEQ_LEN} | INFER: {infer_ms:.2f}ms | MOT: {motion_val:.3f} | [M] Mode [Q] Keluar", (20, h - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.41, (160, 165, 175), 1, cv2.LINE_AA)

            bar_x, bar_y, bar_w = w - 240, h - 34, 210
            cv2.putText(display, "CONFIDENCE", (bar_x, h - 46), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (168, 199, 250), 1, cv2.LINE_AA)
            cv2.rectangle(display, (bar_x, bar_y), (bar_x + bar_w, bar_y + 10), (55, 58, 64), -1)
            fill_w = int(bar_w * min(1.0, current_conf))
            cv2.rectangle(display, (bar_x, bar_y), (bar_x + fill_w, bar_y + 10), (88, 184, 130), -1)

            cv2.imshow("VOKSYA Gesture View (Dual-Model)", display)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("m"):
                mode_idx = (mode_idx + 1) % len(modes)
                last_pred = ""
                debounce_cnt = 0
    finally:
        cap.release()
        cv2.destroyAllWindows()
        pose_landmarker.close()
        landmarker.close()


if __name__ == "__main__":
    main()
