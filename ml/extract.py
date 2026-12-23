"""Ekstrak landmark HandLandmarker (134 fitur khusus tangan) -> tensor (30 x 134).
Membuang frame kosong (tanpa tangan) & mengekstrak jendela aktif dari video kata.
"""
import argparse
import json
import os
import re
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision as mp_vision
from config import SEQ_LEN, NUM_FEATURES, VOCABULARY
from hand_tracker import HandTracker


def compute_body_anchors(pose_lm, lh_lm, rh_lm) -> np.ndarray:
    """16 fitur jarak/offset relatif jari & pergelangan tangan terhadap mata, mulut, dan bahu."""
    out = np.zeros(16, dtype=np.float32)
    if pose_lm is None or len(pose_lm) < 13:
        return out

    def pt2(lm):
        return np.array([float(lm.x), float(lm.y)], dtype=np.float32)

    mid_eye = (pt2(pose_lm[2]) + pt2(pose_lm[5])) * 0.5
    mid_mouth = (pt2(pose_lm[9]) + pt2(pose_lm[10])) * 0.5
    l_sh, r_sh = pt2(pose_lm[11]), pt2(pose_lm[12])
    mid_sh = (l_sh + r_sh) * 0.5
    sh_w = max(0.08, float(np.linalg.norm(l_sh - r_sh)))

    def write_hand_anchor(hand_lm, off):
        if hand_lm is None or len(hand_lm) < 21:
            return
        tip = pt2(hand_lm[8])   # ujung telunjuk (menunjuk mata/mulut/aku/kamu)
        w = pt2(hand_lm[0])     # pergelangan tangan (posisi dada/bahu/tinggi/pendek)
        d_eye = (tip - mid_eye) / sh_w
        d_mouth = (tip - mid_mouth) / sh_w
        d_sh = (w - mid_sh) / sh_w
        out[off + 0] = np.clip(d_eye[0], -3.0, 3.0)
        out[off + 1] = np.clip(d_eye[1], -3.0, 3.0)
        out[off + 2] = np.clip(d_mouth[0], -3.0, 3.0)
        out[off + 3] = np.clip(d_mouth[1], -3.0, 3.0)
        out[off + 4] = np.clip(d_sh[0], -3.0, 3.0)
        out[off + 5] = np.clip(d_sh[1], -3.0, 3.0)
        out[off + 6] = min(3.0, float(np.linalg.norm(d_eye)))
        out[off + 7] = min(3.0, float(np.linalg.norm(d_mouth)))

    write_hand_anchor(lh_lm, 0)
    write_hand_anchor(rh_lm, 8)
    return out


def normalize_landmarks_from_arrays(pose_lm, lh_lm, rh_lm) -> np.ndarray:
    """Normalisasi 150 fitur: 126 bentuk jari + 2 flag + 6 wrist traj + 16 jangkar tubuh (mata/mulut/bahu)."""
    feat = np.zeros(NUM_FEATURES, dtype=np.float32)

    def extract_hand(hand_lm):
        arr = np.zeros((21, 3), dtype=np.float32)
        if hand_lm is None or len(hand_lm) < 21:
            return arr, 0.0, np.zeros(3, dtype=np.float32)
        wrist = np.array([hand_lm[0].x, hand_lm[0].y, hand_lm[0].z], dtype=np.float32)
        mid_mcp = np.array([hand_lm[9].x, hand_lm[9].y, hand_lm[9].z], dtype=np.float32)
        palm_size = float(np.linalg.norm(mid_mcp - wrist))
        scale = max(0.03, palm_size)
        for i in range(21):
            pt = hand_lm[i]
            p = np.array([pt.x, pt.y, pt.z], dtype=np.float32)
            arr[i] = (p - wrist) / scale
        return arr, 1.0, wrist

    lh_pts, lh_flag, lh_w = extract_hand(lh_lm)
    rh_pts, rh_flag, rh_w = extract_hand(rh_lm)

    feat[0:63] = lh_pts.reshape(-1)
    feat[63:126] = rh_pts.reshape(-1)
    feat[126] = lh_flag
    feat[127] = rh_flag
    # Simpan koordinat wrist mentah (skala layar 0..1) untuk trajektori aman tanpa ledakan skala
    feat[128:131] = lh_w * 2.0 if lh_flag > 0 else 0.0
    feat[131:134] = rh_w * 2.0 if rh_flag > 0 else 0.0
    # 16 fitur posisi relatif tangan ke mata, mulut, dan bahu
    feat[134:150] = compute_body_anchors(pose_lm, lh_lm, rh_lm)
    return feat


def finalize_sequence(seq_arr: np.ndarray) -> np.ndarray:
    """Ubah posisi wrist [128:134] menjadi trajektori relatif terhadap frame awal tangan muncul."""
    out = seq_arr.copy()
    for flag_idx, s_idx in [(126, 128), (127, 131)]:
        active = np.where(out[:, flag_idx] > 0.5)[0]
        if len(active) > 0:
            origin = out[active[0], s_idx:s_idx + 3].copy()
            out[active, s_idx:s_idx + 3] = out[active, s_idx:s_idx + 3] - origin
    return out


def resample_sequence(frames: list[np.ndarray], target_len: int = SEQ_LEN) -> np.ndarray:
    if len(frames) == 0:
        return np.zeros((target_len, NUM_FEATURES), dtype=np.float32)
    arr = np.stack(frames, axis=0)
    if len(arr) != target_len:
        indices = np.linspace(0, len(arr) - 1, target_len).astype(int)
        arr = arr[indices]
    return finalize_sequence(arr)


def extract_active_clips(frames: list[np.ndarray]) -> list[np.ndarray]:
    """Buang frame tanpa tangan, lalu ambil klip penuh + sub-jendela aktif + posisi akhir kata."""
    active = [f for f in frames if f[126] > 0.5 or f[127] > 0.5]
    if len(active) < 8:
        active = frames
    clips = [resample_sequence(active, SEQ_LEN)]
    n = len(active)
    if n >= 45:
        win = max(SEQ_LEN, int(n * 0.7))
        for start in [0, (n - win) // 2, n - win]:
            clips.append(resample_sequence(active[start:start + win], SEQ_LEN))
    # Tambahkan klip posisi akhir (30% terakhir) agar kata tetap terbaca saat ditahan di akhir
    if n >= 20:
        tail_len = max(10, int(n * 0.3))
        clips.append(resample_sequence(active[-tail_len:], SEQ_LEN))
    return clips


def parse_label_from_filename(filename: str) -> str:
    stem = os.path.splitext(os.path.basename(filename))[0]
    m = re.match(r"^[HK]\d+_(.+)$", stem, flags=re.IGNORECASE)
    raw = m.group(1) if m else stem
    return raw.lower().replace("-", "_").replace(" ", "_")


def create_hand_extractor():
    hand_model_path = os.path.join(os.path.dirname(__file__), "hand_landmarker.task")
    if not os.path.exists(hand_model_path):
        import urllib.request
        hurl = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
        print(f"Mengunduh HandLandmarker ke {hand_model_path}...")
        urllib.request.urlretrieve(hurl, hand_model_path)

    img_options = mp_vision.HandLandmarkerOptions(
        base_options=mp_tasks.BaseOptions(model_asset_path=hand_model_path),
        running_mode=mp_vision.RunningMode.IMAGE,
        num_hands=2,
        min_hand_detection_confidence=0.20,
        min_hand_presence_confidence=0.20,
    )
    img_landmarker = mp_vision.HandLandmarker.create_from_options(img_options)

    def create_video_landmarker():
        vid_options = mp_vision.HandLandmarkerOptions(
            base_options=mp_tasks.BaseOptions(model_asset_path=hand_model_path),
            running_mode=mp_vision.RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=0.35,
            min_hand_presence_confidence=0.30,
            min_tracking_confidence=0.22,
        )
        return mp_vision.HandLandmarker.create_from_options(vid_options)

    def create_holistic_pose_landmarker():
        holistic_path = os.path.join(os.path.dirname(__file__), "holistic_landmarker.task")
        opts = mp_vision.HolisticLandmarkerOptions(
            base_options=mp_tasks.BaseOptions(model_asset_path=holistic_path),
            running_mode=mp_vision.RunningMode.VIDEO,
            min_pose_detection_confidence=0.35,
            min_pose_presence_confidence=0.35,
        )
        return mp_vision.HolisticLandmarker.create_from_options(opts)

    def process_image_rgb(rgb):
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        hres = img_landmarker.detect(mp_img)
        lh, rh = None, None
        if hres.hand_landmarks:
            dets = []
            for idx, hlm in enumerate(hres.hand_landmarks):
                side = hres.handedness[idx][0].category_name if hres.handedness and idx < len(hres.handedness) else "Right"
                dets.append((side.lower(), hlm, float(hlm[0].x)))
            if len(dets) >= 2:
                d0, d1 = dets[0], dets[1]
                if d0[0] != d1[0]:
                    lh, rh = (d0[1], d1[1]) if d0[0] == "left" else (d1[1], d0[1])
                else:
                    lh, rh = (d0[1], d1[1]) if d0[2] > d1[2] else (d1[1], d0[1])
            elif len(dets) == 1:
                if dets[0][0] == "left":
                    lh = dets[0][1]
                else:
                    rh = dets[0][1]
        return normalize_landmarks_from_arrays(None, lh, rh)

    return img_landmarker, process_image_rgb, create_video_landmarker, create_holistic_pose_landmarker


def collect_items(raw_dir: str):
    items = []
    valid_vid = {".mp4", ".avi", ".mov"}
    valid_img = {".jpg", ".jpeg", ".png"}

    for root, _dirs, files in os.walk(raw_dir):
        rel = os.path.relpath(root, raw_dir)
        for fname in sorted(files):
            ext = os.path.splitext(fname)[1].lower()
            if ext not in valid_vid and ext not in valid_img:
                continue
            fpath = os.path.join(root, fname)
            is_video = ext in valid_vid
            if rel == ".":
                label_name = parse_label_from_filename(fname)
                signer_id = "p01"
            else:
                label_name = os.path.basename(root).lower().replace("-", "_").replace(" ", "_")
                signer_id = fname.split("(")[0].strip().replace(" ", "_") or "p01"
            items.append((fpath, label_name, signer_id, is_video))
    return items


def extract_dataset(raw_dir: str, out_file: str):
    items = collect_items(raw_dir)
    labels = list(dict.fromkeys([lbl for lbl in VOCABULARY if any(it[1] == lbl for it in items)] + [it[1] for it in items]))
    label_to_idx = {lbl: idx for idx, lbl in enumerate(labels)}

    ctx, process_image_rgb, create_video_landmarker, create_holistic_pose_landmarker = create_hand_extractor()
    X, y, signers = [], [], []
    skipped_imgs = 0

    try:
        for path, label_name, signer_id, is_video in items:
            if is_video:
                cap = cv2.VideoCapture(path)
                fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
                vid_lm = create_video_landmarker()
                pose_lm_runner = create_holistic_pose_landmarker()
                tracker = HandTracker(
                    max_hold_frames=2,
                    max_match_dist=0.26,
                    min_handedness_score=0.0,
                    filter_anatomy=False,
                )
                seq = []
                frame_idx = 0
                pose_hits = 0
                try:
                    while True:
                        ret, frame = cap.read()
                        if not ret:
                            break
                        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                        ts_ms = int(frame_idx * 1000.0 / max(1.0, fps))
                        hres = vid_lm.detect_for_video(mp_img, ts_ms)
                        pres = pose_lm_runner.detect_for_video(mp_img, ts_ms)
                        pose_lm = pres.pose_landmarks if pres.pose_landmarks and len(pres.pose_landmarks) >= 13 else None
                        if pose_lm is not None:
                            pose_hits += 1
                        lh, rh, _hl, _hr, _af = tracker.update(hres.hand_landmarks, hres.handedness)
                        seq.append(normalize_landmarks_from_arrays(pose_lm, lh, rh))
                        frame_idx += 1
                finally:
                    pose_lm_runner.close()
                    vid_lm.close()
                    cap.release()
                clips = extract_active_clips(seq)
                for c in clips:
                    X.append(c)
                    y.append(label_to_idx[label_name])
                    signers.append(signer_id)
                active_cnt = sum(1 for f in seq if f[126] > 0.5 or f[127] > 0.5)
                print(f"Ekstrak video [{label_name}]: {os.path.basename(path)} -> {active_cnt}/{len(seq)} tangan | {pose_hits}/{len(seq)} tubuh ({len(clips)} klip)")
            else:
                frame = cv2.imread(path)
                if frame is None:
                    continue
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                feat = process_image_rgb(rgb)
                if feat[126] == 0.0 and feat[127] == 0.0:
                    skipped_imgs += 1
                    continue
                X.append(finalize_sequence(np.tile(feat, (SEQ_LEN, 1))))
                y.append(label_to_idx[label_name])
                signers.append(signer_id)
    finally:
        if hasattr(ctx, "close"):
            ctx.close()

    os.makedirs(os.path.dirname(out_file), exist_ok=True)
    np.savez_compressed(
        out_file,
        X=np.array(X, dtype=np.float32),
        y=np.array(y, dtype=np.int64),
        signers=np.array(signers),
        labels=np.array(labels),
    )
    labels_json = os.path.join(os.path.dirname(out_file), "labels.json")
    with open(labels_json, "w", encoding="utf-8") as f:
        json.dump(labels, f, ensure_ascii=False, indent=2)
    print(f"Selesai: {len(X)} sampel ({len(labels)} kelas), dilewati tanpa tangan: {skipped_imgs}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", default="data/raw_videos")
    parser.add_argument("--out", default="data/processed/bisindo_dataset.npz")
    args = parser.parse_args()
    extract_dataset(args.raw, args.out)
