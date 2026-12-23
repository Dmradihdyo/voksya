"""Dual-Model BISINDO Trainer & Diagnostic Profiler (Dataset Studio + Rekaman Webcam Asli).
1. Static Alphabet Model (AlphaNet MLP, input: [B, 172]) -> UI/models/bisindo_alpha.onnx
2. Dynamic Word Model (WordGRU, input: [B, 30, 194]) -> UI/models/bisindo_words.onnx
"""
import argparse
import json
import os
import time
import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from config import SEQ_LEN
from live_data import load_live, letter_frames, idle_frames
from extract import extract_active_clips, resample_sequence
from palm_features import (
    PALM_FEAT_TOTAL,
    augment_with_palm_features_batch_2d,
    augment_with_palm_features_batch_3d,
    canonicalize_single_hand_batch_128,
)

torch.manual_seed(42)
np.random.seed(42)


class AlphaNet(nn.Module):
    """MLP ringan untuk klasifikasi abjad statis (1 frame = 172 fitur)."""
    def __init__(self, num_classes: int, in_dim: int = 172):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.22),
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.20),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        return self.net(x)


class WordGRU(nn.Module):
    """BiGRU ringan untuk klasifikasi kata dinamis (30 frame x 194 fitur)."""
    def __init__(self, num_classes: int, in_dim: int = 194, hidden: int = 96):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(in_dim, 96),
            nn.LayerNorm(96),
            nn.GELU(),
        )
        self.gru = nn.GRU(
            input_size=96,
            hidden_size=hidden,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=0.2,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden * 2, 128),
            nn.GELU(),
            nn.Dropout(0.22),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        h = self.proj(x)
        out, _ = self.gru(h)
        pooled = 0.5 * out.mean(dim=1) + 0.5 * out[:, -1, :]
        return self.head(pooled)


def mirror_words(X: np.ndarray) -> np.ndarray:
    """Cerminkan urutan gerakan kata L <-> R (bentuk jari, flag, trajektori wrist x, dan jangkar tubuh)."""
    m = X.copy()
    n, t, d = m.shape
    lh = m[:, :, 0:63].reshape(n, t, 21, 3).copy()
    rh = m[:, :, 63:126].reshape(n, t, 21, 3).copy()
    lh[:, :, :, 0] *= -1.0
    rh[:, :, :, 0] *= -1.0
    m[:, :, 0:63] = rh.reshape(n, t, 63)
    m[:, :, 63:126] = lh.reshape(n, t, 63)
    lf = m[:, :, 126].copy()
    rf = m[:, :, 127].copy()
    m[:, :, 126] = rf
    m[:, :, 127] = lf
    wl = m[:, :, 128:131].copy()
    wr = m[:, :, 131:134].copy()
    wl[:, :, 0] *= -1.0
    wr[:, :, 0] *= -1.0
    m[:, :, 128:131] = wr
    m[:, :, 131:134] = wl
    if d >= 150:
        al = m[:, :, 134:142].copy()
        ar = m[:, :, 142:150].copy()
        for dx_idx in (0, 2, 4):
            al[:, :, dx_idx] *= -1.0
            ar[:, :, dx_idx] *= -1.0
        m[:, :, 134:142] = ar
        m[:, :, 142:150] = al
    return m


def augment_alpha(X: np.ndarray, reps: int = 10, allow_dropout: bool = True) -> np.ndarray:
    """Augmentasi bentuk tangan statis: rotasi, skala, noise, hand-dropout, lalu kanonisasi 1-tangan L->R."""
    out = []
    for _ in range(reps):
        x = X.copy()
        n = len(x)
        angles = np.deg2rad(np.random.uniform(-12.0, 12.0, size=n))
        scales = np.random.uniform(0.88, 1.12, size=(n, 1, 1)).astype(np.float32)
        pts = x[:, :126].reshape(n, -1, 3)
        cos_a = np.cos(angles)[:, None]
        sin_a = np.sin(angles)[:, None]
        rx = pts[:, :, 0] * cos_a - pts[:, :, 1] * sin_a
        ry = pts[:, :, 0] * sin_a + pts[:, :, 1] * cos_a
        pts[:, :, 0] = rx
        pts[:, :, 1] = ry
        pts = pts * scales + np.random.normal(0, 0.016, size=pts.shape).astype(np.float32)
        x[:, :126] = pts.reshape(n, -1)

        if allow_dropout:
            for i in range(n):
                if x[i, 126] > 0.5 and x[i, 127] > 0.5:
                    r = np.random.rand()
                    if r < 0.15:
                        x[i, 0:63] = 0.0
                        x[i, 126] = 0.0
                    elif r < 0.30:
                        x[i, 63:126] = 0.0
                        x[i, 127] = 0.0
        out.append(canonicalize_single_hand_batch_128(x))
    return np.concatenate(out, axis=0)


def augment_words(X: np.ndarray, reps: int = 8) -> np.ndarray:
    """Augmentasi urutan gerakan kata: skala, rotasi, noise, mirror L<->R (kiri/kanan bebas)."""
    out = []
    X_base = np.concatenate([X, mirror_words(X)], axis=0)
    for _ in range(reps):
        batch = X_base.copy()
        for i in range(len(batch)):
            x = batch[i]
            scale = np.random.uniform(0.88, 1.12)
            angle = np.deg2rad(np.random.uniform(-9.0, 9.0))
            cos_a, sin_a = np.cos(angle), np.sin(angle)
            pts = x[:, :126].reshape(SEQ_LEN, -1, 3)
            rx = pts[:, :, 0] * cos_a - pts[:, :, 1] * sin_a
            ry = pts[:, :, 0] * sin_a + pts[:, :, 1] * cos_a
            pts[:, :, 0] = rx
            pts[:, :, 1] = ry
            x[:, :126] = (pts * scale).reshape(SEQ_LEN, -1) + np.random.normal(0, 0.016, (SEQ_LEN, 126)).astype(np.float32)
            x[:, 128:134] = x[:, 128:134] * scale + np.random.normal(0, 0.02, (SEQ_LEN, 6)).astype(np.float32)
            if x.shape[1] >= 150:
                x[:, 134:150] = x[:, 134:150] + np.random.normal(0, 0.025, (SEQ_LEN, 16)).astype(np.float32)
        out.append(batch)
    return np.concatenate(out, axis=0)


def top_confusion_pairs(y_true, y_pred, labels, k=5):
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(labels))))
    pairs = []
    for i in range(len(labels)):
        for j in range(len(labels)):
            if i != j and cm[i, j] > 0:
                pairs.append((int(cm[i, j]), str(labels[i]), str(labels[j])))
    pairs.sort(reverse=True)
    return pairs[:k]


def export_single_onnx(model, dummy, out_path):
    ext = out_path + ".data"
    if os.path.exists(ext):
        os.remove(ext)
    torch.onnx.export(
        model, dummy, out_path,
        export_params=True, opset_version=17, dynamo=False,
        input_names=["input"], output_names=["logits"],
    )
    m = onnx.load(out_path, load_external_data=True)
    onnx.save_model(m, out_path, save_as_external_data=False)
    if os.path.exists(ext):
        os.remove(ext)


def benchmark_onnx(onnx_path, sample_input, runs=50):
    sess = ort.InferenceSession(onnx_path)
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        sess.run(None, {"input": sample_input})
        times.append((time.perf_counter() - t0) * 1000.0)
    return float(np.median(times)), float(np.percentile(times, 95))


def synth_open_palm_diam(count: int = 120) -> np.ndarray:
    """Sintesis pose telapak terbuka 5 jari merenggang (pose netral bukan isyarat BISINDO) -> kelas diam."""
    out = np.zeros((count, 128), dtype=np.float32)
    base = np.array([
        [0.00,  0.00, 0.00],
        [0.34, -0.18, 0.00], [0.62, -0.45, 0.00], [0.85, -0.68, 0.00], [1.05, -0.88, 0.00],
        [0.30, -0.96, 0.00], [0.40, -1.35, 0.00], [0.46, -1.62, 0.00], [0.52, -1.88, 0.00],
        [0.00, -1.00, 0.00], [0.00, -1.45, 0.00], [0.00, -1.78, 0.00], [0.00, -2.05, 0.00],
        [-0.28, -0.94, 0.00], [-0.36, -1.34, 0.00], [-0.42, -1.64, 0.00], [-0.48, -1.88, 0.00],
        [-0.54, -0.82, 0.00], [-0.68, -1.12, 0.00], [-0.78, -1.35, 0.00], [-0.88, -1.56, 0.00],
    ], dtype=np.float32)
    for i in range(count):
        pts = base.copy()
        spread = np.random.uniform(0.75, 1.35)
        pts[:, 0] *= spread
        scale = np.random.uniform(0.85, 1.18)
        angle = np.deg2rad(np.random.uniform(-22.0, 22.0))
        ca, sa = np.cos(angle), np.sin(angle)
        rx = pts[:, 0] * ca - pts[:, 1] * sa
        ry = pts[:, 0] * sa + pts[:, 1] * ca
        pts[:, 0], pts[:, 1] = rx, ry
        pts = pts * scale + np.random.normal(0, 0.035, pts.shape).astype(np.float32)
        out[i, 63:126] = pts.reshape(-1)
        out[i, 127] = 1.0
    return out


def train_and_report_alpha(X_all, y_all, s_all, all_labels, out_dir, use_geom=True, export=True, live=None):
    alpha_indices = [i for i, l in enumerate(all_labels) if len(l) == 1]
    alpha_labels = [str(all_labels[i]) for i in alpha_indices] + ["diam"]
    remap = {old: new for new, old in enumerate(alpha_indices)}
    diam_id = len(alpha_labels) - 1

    mask = np.isin(y_all, alpha_indices)
    X_photo = canonicalize_single_hand_batch_128(X_all[mask, 0, :128])
    y_photo = np.array([remap[int(c)] for c in y_all[mask]], dtype=np.int64)
    s_photo = s_all[mask].astype("U32")

    in_dim = 128 + (PALM_FEAT_TOTAL if use_geom else 0)

    def featurize(arr):
        return augment_with_palm_features_batch_2d(arr) if use_geom else arr

    X_live = np.zeros((0, 128), dtype=np.float32)
    y_live = np.zeros((0,), dtype=np.int64)
    s_live = np.zeros((0,), dtype="U32")
    idle_by_take = {}
    if live:
        lx, ly, ls = [], [], []
        for lbl, take, arr in live["letter"]:
            if lbl in alpha_labels:
                fr = letter_frames(arr, max_frames=10)
                if len(fr):
                    lx.append(fr)
                    ly += [alpha_labels.index(lbl)] * len(fr)
                    ls += [f"live_take{take}"] * len(fr)
        if lx:
            X_live = canonicalize_single_hand_batch_128(np.concatenate(lx, axis=0))
            y_live = np.array(ly, dtype=np.int64)
            s_live = np.array(ls, dtype="U32")
        for _lbl, take, arr in live["idle"]:
            fr = idle_frames(arr, step=1)
            if len(fr):
                idle_by_take[f"live_take{take}"] = canonicalize_single_hand_batch_128(fr)
        print(f"[LIVE ABJAD] huruf frame: {len(X_live)} ({len(live['letter'])} rekaman) | idle frame: {sum(len(v) for v in idle_by_take.values())}")

    diam_zero = np.zeros((60, 128), dtype=np.float32)
    diam_tiny = np.random.normal(0, 0.05, (40, 128)).astype(np.float32)
    diam_tiny[:, 126:128] = 0.0
    diam_open = synth_open_palm_diam(120)
    base_diam_raw = np.concatenate([diam_zero, diam_tiny, diam_open], axis=0)

    def build_diam(exclude_take: str | None = None):
        parts = [base_diam_raw]
        for tk, fr in idle_by_take.items():
            if tk != exclude_take:
                parts.append(augment_alpha(fr, reps=3, allow_dropout=False))
        raw = np.concatenate(parts, axis=0)
        return featurize(raw), np.full(len(raw), diam_id, dtype=np.int64)

    def fit_model(Xt, yt, epochs=45):
        m = AlphaNet(len(alpha_labels), in_dim=in_dim)
        opt = torch.optim.AdamW(m.parameters(), lr=2.2e-3, weight_decay=2e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        loss_fn = nn.CrossEntropyLoss(label_smoothing=0.04)
        loader = DataLoader(TensorDataset(torch.from_numpy(Xt), torch.from_numpy(yt)), batch_size=128, shuffle=True)
        for _ in range(epochs):
            m.train()
            for xb, yb in loader:
                opt.zero_grad()
                loss_fn(m(xb), yb).backward()
                opt.step()
            sched.step()
        m.eval()
        return m

    print("=== EVALUASI ABJAD STATIS ===")
    if len(X_live):
        # 1) Domain-gap: latih foto studio saja -> uji di webcam asli
        Xd0, yd0 = featurize(base_diam_raw), np.full(len(base_diam_raw), diam_id, dtype=np.int64)
        Xtr0 = np.concatenate([featurize(augment_alpha(X_photo, reps=10)), Xd0], axis=0)
        ytr0 = np.concatenate([np.tile(y_photo, 10), yd0], axis=0)
        m_gap = fit_model(Xtr0, ytr0, epochs=40)
        with torch.no_grad():
            p_gap = m_gap(torch.from_numpy(featurize(X_live))).argmax(dim=1).numpy()
        gap_acc = accuracy_score(y_live, p_gap)
        print(f"  [SEBELUM DATA LIVE: latih foto -> uji WEBCAM] unseen_acc={gap_acc*100:.2f}% | top_conf={top_confusion_pairs(y_live, p_gap, alpha_labels, 4)}")

        # 2) Leave-One-Take-Out ketat pada rekaman WEBCAM (tanpa kebocoran idle maupun huruf!)
        loto_accs, loto_f1s, idle_rejs = [], [], []
        all_va_y, all_va_p = [], []
        for tk in sorted(set(s_live)):
            va_m = s_live == tk
            tr_m = ~va_m
            Xd_tk, yd_tk = build_diam(exclude_take=tk)
            Xtr_p = featurize(augment_alpha(X_photo, reps=6))
            ytr_p = np.tile(y_photo, 6)
            Xtr_l = featurize(augment_alpha(X_live[tr_m], reps=10, allow_dropout=False))
            ytr_l = np.tile(y_live[tr_m], 10)
            Xt = np.concatenate([Xtr_p, Xtr_l, Xd_tk], axis=0)
            yt = np.concatenate([ytr_p, ytr_l, yd_tk], axis=0)
            em = fit_model(Xt, yt, epochs=45)
            with torch.no_grad():
                pv = em(torch.from_numpy(featurize(X_live[va_m]))).argmax(dim=1).numpy()
            acc = accuracy_score(y_live[va_m], pv)
            f1 = f1_score(y_live[va_m], pv, average="macro", zero_division=0)
            loto_accs.append(acc)
            loto_f1s.append(f1)
            all_va_y.append(y_live[va_m])
            all_va_p.append(pv)
            idle_str = ""
            if tk in idle_by_take:
                with torch.no_grad():
                    pi = em(torch.from_numpy(featurize(idle_by_take[tk]))).argmax(dim=1).numpy()
                irej = float(np.mean(pi == diam_id))
                idle_rejs.append(irej)
                idle_str = f" | unseen_idle->diam={irej*100:.1f}%"
            print(f"  [WEBCAM LOTO {tk:10s}] unseen_acc={acc*100:.2f}% | macro_f1={f1:.3f}{idle_str} | top_conf={top_confusion_pairs(y_live[va_m], pv, alpha_labels, 3)}")

        ay = np.concatenate(all_va_y)
        ap = np.concatenate(all_va_p)
        print(f"  >> MEAN WEBCAM UNSEEN ACC : {np.mean(loto_accs)*100:.2f}% (naik dari {gap_acc*100:.2f}%) | macro_f1={np.mean(loto_f1s):.3f}")
        if idle_rejs:
            print(f"  >> MEAN UNSEEN IDLE->DIAM : {np.mean(idle_rejs)*100:.2f}%")
        print(f"  >> TOP CONFUSION WEBCAM   : {top_confusion_pairs(ay, ap, alpha_labels, 6)}")

    if not export:
        return

    # Model produksi final: gabungkan semua foto + SEMUA rekaman webcam (bobot webcam lebih kuat) + semua idle asli
    Xd_all, yd_all = build_diam(exclude_take=None)
    parts_x = [featurize(augment_alpha(X_photo, reps=6)), Xd_all]
    parts_y = [np.tile(y_photo, 6), yd_all]
    if len(X_live):
        parts_x.insert(1, featurize(augment_alpha(X_live, reps=12, allow_dropout=False)))
        parts_y.insert(1, np.tile(y_live, 12))
    final_model = fit_model(np.concatenate(parts_x, axis=0), np.concatenate(parts_y, axis=0), epochs=50)

    onnx_path = os.path.join(out_dir, "bisindo_alpha.onnx")
    export_single_onnx(final_model, torch.randn(1, in_dim, dtype=torch.float32), onnx_path)
    with open(os.path.join(out_dir, "alpha_labels.json"), "w", encoding="utf-8") as f:
        json.dump(alpha_labels, f, ensure_ascii=False, indent=2)
    p50, p95 = benchmark_onnx(onnx_path, np.zeros((1, in_dim), dtype=np.float32))
    print(f"Exported bisindo_alpha.onnx ({os.path.getsize(onnx_path)/1024:.1f} KB) | p50={p50:.2f}ms, p95={p95:.2f}ms")


def train_and_report_words(X_all, y_all, all_labels, out_dir, use_geom=True, export=True, live=None):
    word_indices = [i for i, l in enumerate(all_labels) if len(l) > 1]
    word_labels = [str(all_labels[i]) for i in word_indices] + ["diam"]
    remap = {old: new for new, old in enumerate(word_indices)}
    diam_id = len(word_labels) - 1

    mask = np.isin(y_all, word_indices)
    X_vid = X_all[mask]
    y_vid = np.array([remap[int(c)] for c in y_all[mask]], dtype=np.int64)

    base_dim = int(X_vid.shape[2])
    in_dim = base_dim + (PALM_FEAT_TOTAL if use_geom else 0)

    def featurize(arr):
        return augment_with_palm_features_batch_3d(arr) if use_geom else arr

    alpha_indices = [i for i, l in enumerate(all_labels) if len(l) == 1]
    X_alpha_seq = X_all[np.isin(y_all, alpha_indices)]
    diam_static = np.concatenate([X_alpha_seq, mirror_words(X_alpha_seq)], axis=0).copy()
    diam_static[:, :, :126] += np.random.normal(0, 0.025, diam_static[:, :, :126].shape).astype(np.float32)
    drift = np.linspace(0.0, 1.0, SEQ_LEN, dtype=np.float32)[None, :, None]
    diam_static[:, :, 128:134] += drift * np.random.uniform(-0.08, 0.08, (len(diam_static), 1, 6)).astype(np.float32)

    diam_zero = np.zeros((40, SEQ_LEN, base_dim), dtype=np.float32)
    diam_rand = np.zeros((60, SEQ_LEN, base_dim), dtype=np.float32)
    diam_rand[:, :, :126] = np.random.normal(0, 0.45, (60, SEQ_LEN, 126)).astype(np.float32)
    diam_rand[:, :, 126:128] = 1.0
    diam_rand[:, :, 128:134] = np.random.normal(0, 0.25, (60, SEQ_LEN, 6)).astype(np.float32)
    if base_dim >= 150:
        diam_rand[:, :, 134:150] = np.random.normal(0, 0.45, (60, SEQ_LEN, 16)).astype(np.float32)

    live_clips_x, live_clips_y, live_clips_t, live_clips_primary = [], [], [], []
    idle_wins_by_take = {}
    live_static_letters = []
    if live:
        for lbl, take, arr in live["word"]:
            if lbl in word_labels:
                clips = extract_active_clips(list(arr))
                for ci, c in enumerate(clips):
                    live_clips_x.append(c)
                    live_clips_y.append(word_labels.index(lbl))
                    live_clips_t.append(f"live_take{take}")
                    live_clips_primary.append(ci == 0)
        for _lbl, take, arr in live["idle"]:
            fr = arr[(arr[:, 126] > 0.5) | (arr[:, 127] > 0.5)]
            wins = []
            for st in range(0, max(0, len(fr) - SEQ_LEN + 1), 6):
                wins.append(resample_sequence(list(fr[st:st + SEQ_LEN]), SEQ_LEN))
            if wins:
                w_arr = np.stack(wins, axis=0).astype(np.float32)
                idle_wins_by_take[f"live_take{take}"] = np.concatenate([w_arr, mirror_words(w_arr)], axis=0)
        for _lbl, _take, arr in live["letter"]:
            act = [f for f in arr if f[126] > 0.5 or f[127] > 0.5]
            if len(act) >= 6:
                live_static_letters.append(resample_sequence(act, SEQ_LEN))

    X_live = np.stack(live_clips_x, axis=0).astype(np.float32) if live_clips_x else np.zeros((0, SEQ_LEN, base_dim), np.float32)
    y_live = np.array(live_clips_y, dtype=np.int64)
    t_live = np.array(live_clips_t, dtype="U32")
    p_live = np.array(live_clips_primary, dtype=bool)
    X_live_letters = np.stack(live_static_letters, axis=0).astype(np.float32) if live_static_letters else np.zeros((0, SEQ_LEN, base_dim), np.float32)
    if len(X_live_letters):
        X_live_letters = np.concatenate([X_live_letters, mirror_words(X_live_letters)], axis=0)

    if live:
        print(f"[LIVE KATA] klip kata: {len(X_live)} ({int(p_live.sum())} rekaman utama) | jendela idle: {sum(len(v) for v in idle_wins_by_take.values())} | huruf statis->diam: {len(X_live_letters)}")

    def build_word_diam(exclude_take: str | None = None):
        parts = [diam_zero, diam_rand, diam_static]
        if len(X_live_letters):
            parts.append(X_live_letters)
        for tk, w_arr in idle_wins_by_take.items():
            if tk != exclude_take:
                parts.append(w_arr)
                parts.append(w_arr)
        raw = np.concatenate(parts, axis=0)
        return featurize(raw), np.full(len(raw), diam_id, dtype=np.int64)

    def fit_words(Xt, yt, epochs=40):
        m = WordGRU(len(word_labels), in_dim=in_dim)
        o = torch.optim.AdamW(m.parameters(), lr=2e-3, weight_decay=1.5e-4)
        sc = torch.optim.lr_scheduler.CosineAnnealingLR(o, T_max=epochs)
        lf = nn.CrossEntropyLoss(label_smoothing=0.04)
        ld = DataLoader(TensorDataset(torch.from_numpy(Xt), torch.from_numpy(yt)), batch_size=64, shuffle=True)
        for _ in range(epochs):
            m.train()
            for xb, yb_ in ld:
                o.zero_grad()
                lf(m(xb), yb_).backward()
                o.step()
            sc.step()
        m.eval()
        return m

    print("=== EVALUASI KATA DINAMIS ===")
    if len(X_live):
        # 1) Domain-gap: latih video peraga lama -> uji di rekaman webcam Anda
        Xd0_raw = np.concatenate([diam_zero, diam_rand, diam_static], axis=0)
        Xd0, yd0 = featurize(Xd0_raw), np.full(len(Xd0_raw), diam_id, dtype=np.int64)
        yb_vid = np.concatenate([y_vid, y_vid], axis=0)
        Xt0 = np.concatenate([featurize(augment_words(X_vid, reps=6)), Xd0], axis=0)
        yt0 = np.concatenate([np.tile(yb_vid, 6), yd0], axis=0)
        m0 = fit_words(Xt0, yt0, epochs=32)
        va_primary = X_live[p_live]
        y_primary = y_live[p_live]
        with torch.no_grad():
            p0 = m0(torch.from_numpy(featurize(va_primary))).argmax(dim=1).numpy()
        gap_acc = accuracy_score(y_primary, p0)
        print(f"  [SEBELUM DATA LIVE: latih video lama -> uji WEBCAM] unseen_acc={gap_acc*100:.2f}% | top_conf={top_confusion_pairs(y_primary, p0, word_labels, 5)}")

        # 2) Leave-One-Take-Out ketat pada 54 rekaman kata WEBCAM (uji hanya pada klip utama take yang di-holdout!)
        loto_accs, loto_f1s = [], []
        all_wy, all_wp = [], []
        for tk in sorted(set(t_live)):
            va_m = (t_live == tk) & p_live
            tr_m = t_live != tk
            Xd_tk, yd_tk = build_word_diam(exclude_take=tk)
            Xtr_v = featurize(augment_words(X_vid, reps=4))
            ytr_v = np.tile(np.concatenate([y_vid, y_vid]), 4)
            Xtr_l = featurize(augment_words(X_live[tr_m], reps=7))
            ytr_l = np.tile(np.concatenate([y_live[tr_m], y_live[tr_m]]), 7)
            Xt = np.concatenate([Xtr_v, Xtr_l, Xd_tk], axis=0)
            yt = np.concatenate([ytr_v, ytr_l, yd_tk], axis=0)
            mw = fit_words(Xt, yt, epochs=38)
            with torch.no_grad():
                pv = mw(torch.from_numpy(featurize(X_live[va_m]))).argmax(dim=1).numpy()
            acc = accuracy_score(y_live[va_m], pv)
            f1 = f1_score(y_live[va_m], pv, average="macro", zero_division=0)
            loto_accs.append(acc)
            loto_f1s.append(f1)
            all_wy.append(y_live[va_m])
            all_wp.append(pv)
            print(f"  [WEBCAM LOTO {tk:10s}] unseen_acc={acc*100:.2f}% | macro_f1={f1:.3f} | top_conf={top_confusion_pairs(y_live[va_m], pv, word_labels, 3)}")

        wy = np.concatenate(all_wy)
        wp = np.concatenate(all_wp)
        print(f"  >> MEAN WEBCAM WORD UNSEEN ACC : {np.mean(loto_accs)*100:.2f}% (naik dari {gap_acc*100:.2f}%) | macro_f1={np.mean(loto_f1s):.3f}")
        print(f"  >> TOP CONFUSION WORD WEBCAM   : {top_confusion_pairs(wy, wp, word_labels, 6)}")

    if not export:
        return

    # Model produksi final: gabungkan video + SEMUA 54 rekaman kata webcam (bobot webcam utama) + semua diam
    Xd_all, yd_all = build_word_diam(exclude_take=None)
    parts_x = [featurize(augment_words(X_vid, reps=5)), Xd_all]
    parts_y = [np.tile(np.concatenate([y_vid, y_vid]), 5), yd_all]
    if len(X_live):
        parts_x.insert(1, featurize(augment_words(X_live, reps=9)))
        parts_y.insert(1, np.tile(np.concatenate([y_live, y_live]), 9))
    model = fit_words(np.concatenate(parts_x, axis=0), np.concatenate(parts_y, axis=0), epochs=42)

    onnx_path = os.path.join(out_dir, "bisindo_words.onnx")
    export_single_onnx(model, torch.randn(1, SEQ_LEN, in_dim, dtype=torch.float32), onnx_path)
    with open(os.path.join(out_dir, "word_labels.json"), "w", encoding="utf-8") as f:
        json.dump(word_labels, f, ensure_ascii=False, indent=2)
    p50, p95 = benchmark_onnx(onnx_path, np.zeros((1, SEQ_LEN, in_dim), dtype=np.float32))
    print(f"Exported bisindo_words.onnx ({os.path.getsize(onnx_path)/1024:.1f} KB) | p50={p50:.2f}ms, p95={p95:.2f}ms")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-geom", action="store_true", help="Nonaktifkan 44 fitur geometri telapak L/R (A/B test)")
    parser.add_argument("--no-export", action="store_true", help="Hanya evaluasi tanpa menimpa file ONNX")
    args = parser.parse_args()

    d = np.load("data/processed/bisindo_dataset.npz", allow_pickle=True)
    X_all, y_all, s_all, all_labels = d["X"], d["y"], d["signers"], list(d["labels"])
    out_dir = os.path.join("..", "UI", "models")
    os.makedirs(out_dir, exist_ok=True)
    use_geom = not args.no_geom
    live = load_live()
    if not (live["letter"] or live["word"] or live["idle"]):
        live = None
        print("[INFO] Belum ada rekaman webcam (ml/data/live).")
    train_and_report_alpha(X_all, y_all, s_all, all_labels, out_dir, use_geom=use_geom, export=not args.no_export, live=live)
    train_and_report_words(X_all, y_all, all_labels, out_dir, use_geom=use_geom, export=not args.no_export, live=live)


if __name__ == "__main__":
    main()
