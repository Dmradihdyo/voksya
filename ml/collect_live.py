r"""Perekam data dari WEBCAM SENDIRI (domain asli saat uji coba) untuk huruf, kata, dan 'diam'.

Jalankan dari root proyek:
  .\ml\.venv\Scripts\python.exe ml\collect_live.py --only letters   (26 huruf x 3 rekaman, ~5 menit)
  .\ml\.venv\Scripts\python.exe ml\collect_live.py --only idle      (tangan bukan isyarat, 3 x 15 detik)
  .\ml\.venv\Scripts\python.exe ml\collect_live.py --only words     (18 kata x 3 rekaman, ~5 menit)

Kontrol: [SPASI] mulai rekaman | [S] lewati | [R] ulangi rekaman terakhir | [Q] keluar.
Bisa dihentikan kapan saja; saat dijalankan lagi, otomatis melanjutkan yang belum ada.
"""
import argparse
import os
import time
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision as mp_vision
from config import WORDS, ALPHABET
from extract import normalize_landmarks_from_arrays
from hand_tracker import HandTracker
from live_data import LIVE_DIR
from test_gesture import draw_hand_skeleton_mirrored, draw_corner_box, draw_body_anchors_mirrored

IDLE_HINTS = [
    "Tangan santai: angkat-turunkan, buka-genggam bebas (BUKAN isyarat)",
    "Gerakkan tangan acak: garuk, rapikan rambut, pegang dagu, lambaikan",
    "Tangan diam di depan kamera dalam berbagai pose natural",
]


class Pipeline:
    def __init__(self):
        base = os.path.dirname(os.path.abspath(__file__))
        self.hand = mp_vision.HandLandmarker.create_from_options(
            mp_vision.HandLandmarkerOptions(
                base_options=mp_tasks.BaseOptions(model_asset_path=os.path.join(base, "hand_landmarker.task")),
                running_mode=mp_vision.RunningMode.VIDEO,
                num_hands=2,
                min_hand_detection_confidence=0.52,
                min_hand_presence_confidence=0.48,
                min_tracking_confidence=0.35,
            )
        )
        self.pose = mp_vision.HolisticLandmarker.create_from_options(
            mp_vision.HolisticLandmarkerOptions(
                base_options=mp_tasks.BaseOptions(model_asset_path=os.path.join(base, "holistic_landmarker.task")),
                running_mode=mp_vision.RunningMode.VIDEO,
                min_pose_detection_confidence=0.35,
                min_pose_presence_confidence=0.35,
            )
        )
        self.tracker = HandTracker(max_hold_frames=2, max_match_dist=0.26, min_handedness_score=0.65)
        self.last_ts = 0

    def reset(self):
        self.tracker.reset()

    def step(self, bgr):
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        ts = max(self.last_ts + 1, int(time.perf_counter() * 1000))
        self.last_ts = ts
        res = self.hand.detect_for_video(mp_img, ts)
        pres = self.pose.detect_for_video(mp_img, ts)
        pose_lm = pres.pose_landmarks if pres.pose_landmarks and len(pres.pose_landmarks) >= 13 else None
        lh, rh, hl, hr, fresh = self.tracker.update(res.hand_landmarks, res.handedness)
        feat = normalize_landmarks_from_arrays(pose_lm, lh, rh)
        has = bool(fresh and (feat[126] == 1.0 or feat[127] == 1.0))
        return feat, has, lh, rh, hl, hr, pose_lm

    def close(self):
        self.hand.close()
        self.pose.close()


def count_takes(kind, label):
    d = os.path.join(LIVE_DIR, kind, label)
    return len([f for f in os.listdir(d) if f.endswith(".npy")]) if os.path.isdir(d) else 0


def build_plan(only, reps_letter, reps_word, reps_idle, idle_secs):
    plan = []
    if only in ("all", "letters"):
        for rep in range(reps_letter):
            for l in ALPHABET:
                if count_takes("letter", l) <= rep:
                    plan.append(("letter", l, 2.2, f"Tahan isyarat HURUF {l.upper()} (stabil, jangan gerak)"))
    if only in ("all", "idle"):
        for rep in range(reps_idle):
            if count_takes("idle", "diam") <= rep:
                plan.append(("idle", "diam", idle_secs, IDLE_HINTS[rep % len(IDLE_HINTS)]))
    if only in ("all", "words"):
        for rep in range(reps_word):
            for wd in WORDS:
                if count_takes("word", wd) <= rep:
                    plan.append(("word", wd, 3.5, f"Peragakan KATA {wd.upper()} dari awal sampai selesai"))
    return plan


def save_take(kind, label, frames):
    d = os.path.join(LIVE_DIR, kind, label)
    os.makedirs(d, exist_ok=True)
    n = count_takes(kind, label) + 1
    path = os.path.join(d, f"take_{n}.npy")
    np.save(path, np.stack(frames, axis=0).astype(np.float32))
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="all", choices=["all", "letters", "words", "idle"])
    ap.add_argument("--reps-letter", type=int, default=3)
    ap.add_argument("--reps-word", type=int, default=3)
    ap.add_argument("--reps-idle", type=int, default=3)
    ap.add_argument("--idle-secs", type=float, default=15.0)
    args = ap.parse_args()

    plan = build_plan(args.only, args.reps_letter, args.reps_word, args.reps_idle, args.idle_secs)
    if not plan:
        print("Semua rekaman untuk mode ini sudah lengkap.")
        return
    print(f"{len(plan)} rekaman tersisa. SPASI=mulai, S=lewati, R=ulangi terakhir, Q=keluar.")

    pipe = Pipeline()
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 960)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 540)

    idx, state, t_state = 0, "wait", time.time()
    buf, saved, msg = [], [], ""
    COUNT = 1.5
    try:
        while idx < len(plan):
            ret, raw = cap.read()
            if not ret:
                break
            h, w, _ = raw.shape
            kind, label, dur, hint = plan[idx]
            feat, has, lh, rh, hl, hr, pose_lm = pipe.step(raw)
            disp = cv2.flip(raw, 1)
            draw_body_anchors_mirrored(disp, pose_lm, w, h)
            if lh is not None and not hl:
                a = draw_hand_skeleton_mirrored(disp, lh, (130, 238, 196), w, h)
                draw_corner_box(disp, *a, (130, 238, 196), "L  TRACK")
            if rh is not None and not hr:
                a = draw_hand_skeleton_mirrored(disp, rh, (250, 199, 168), w, h)
                draw_corner_box(disp, *a, (250, 199, 168), "R  TRACK")

            now = time.time()
            if state == "count" and now - t_state >= COUNT:
                state, t_state, buf = "rec", now, []
                pipe.reset()
            elif state == "rec":
                if kind == "letter":
                    if has:
                        buf.append(feat)
                else:
                    buf.append(feat if has else np.concatenate([np.zeros(126, np.float32), np.zeros(24, np.float32)]))
                if now - t_state >= dur:
                    n_hand = sum(1 for f in buf if f[126] > 0.5 or f[127] > 0.5)
                    need = {"letter": 10, "word": 12, "idle": 20}[kind]
                    if n_hand >= need:
                        saved.append(save_take(kind, label, buf))
                        idx += 1
                        msg = f"OK tersimpan ({n_hand} frame tangan)"
                    else:
                        msg = f"GAGAL: tangan terdeteksi hanya {n_hand} frame, ulangi"
                    state, t_state = "wait", now

            bar_col = (60, 60, 200) if state == "rec" else (40, 40, 40)
            cv2.rectangle(disp, (0, 0), (w, 92), bar_col if state == "rec" else (24, 26, 30), -1)
            head = {"wait": "SIAP", "count": "BERSIAP", "rec": "MEREKAM"}[state]
            cv2.putText(disp, f"[{idx + 1}/{len(plan)}] {head}: {label.upper()}", (16, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(disp, hint, (16, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (210, 220, 235), 1, cv2.LINE_AA)
            if state == "wait":
                cv2.putText(disp, "Tekan SPASI untuk mulai | S lewati | R ulangi | Q keluar", (16, 84), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (150, 200, 255), 1, cv2.LINE_AA)
            elif state == "count":
                cv2.putText(disp, f"{max(0.0, COUNT - (now - t_state)):.1f}s", (w // 2 - 40, h // 2), cv2.FONT_HERSHEY_SIMPLEX, 2.2, (255, 255, 255), 4, cv2.LINE_AA)
            else:
                frac = min(1.0, (now - t_state) / dur)
                cv2.rectangle(disp, (16, 80), (16 + int((w - 32) * frac), 88), (255, 255, 255), -1)
            if msg:
                cv2.putText(disp, msg, (16, h - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (120, 255, 160) if msg.startswith("OK") else (120, 120, 255), 2, cv2.LINE_AA)

            cv2.imshow("VOKSYA Perekam Data Webcam", disp)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == 32 and state == "wait":
                state, t_state, msg = "count", time.time(), ""
                pipe.reset()
            elif key == ord("s") and state == "wait":
                idx += 1
            elif key == ord("r") and saved and state == "wait":
                os.remove(saved.pop())
                idx = max(0, idx - 1)
                msg = "Rekaman terakhir dihapus, ulangi"
    finally:
        cap.release()
        cv2.destroyAllWindows()
        pipe.close()
    print("Selesai/berhenti. Rekaman tersimpan di", LIVE_DIR)


if __name__ == "__main__":
    main()
