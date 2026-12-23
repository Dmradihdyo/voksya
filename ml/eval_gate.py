"""Ukur false-trigger (tangan bukan isyarat terbaca sebagai huruf) pada berbagai gate.
Negatif = semua frame tangan dari video kata (gerak bebas/transisi) + telapak terbuka sintetis.
"""
import json
import os
import numpy as np
import onnxruntime as ort
from palm_features import canonicalize_single_hand_batch_128, augment_with_palm_features_batch_2d
from train_dual import synth_open_palm_diam


def softmax(z):
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def probs_of(sess, frames128):
    f = augment_with_palm_features_batch_2d(canonicalize_single_hand_batch_128(frames128)).astype(np.float32)
    logits = np.concatenate([sess.run(None, {"input": f[i:i + 1]})[0] for i in range(len(f))], axis=0)
    return softmax(logits)


def gate_pass(p, labels, conf, margin):
    order = np.argsort(p, axis=1)[:, ::-1]
    p1 = p[np.arange(len(p)), order[:, 0]]
    p2 = p[np.arange(len(p)), order[:, 1]]
    top = order[:, 0]
    non_diam = np.array([labels[i] != "diam" for i in top])
    return non_diam & (p1 >= conf) & ((p1 - p2) >= margin), top


def main():
    base = os.path.dirname(os.path.abspath(__file__))
    d = np.load(os.path.join(base, "data", "processed", "bisindo_dataset.npz"), allow_pickle=True)
    X, y, labels = d["X"], d["y"], list(d["labels"])
    al = json.load(open(os.path.join(base, "..", "UI", "models", "alpha_labels.json")))
    sess = ort.InferenceSession(os.path.join(base, "..", "UI", "models", "bisindo_alpha.onnx"))

    word_idx = [i for i, l in enumerate(labels) if len(l) > 1]
    wm = np.isin(y, word_idx)
    fr = X[wm].reshape(-1, X.shape[2])
    fr = fr[(fr[:, 126] > 0.5) | (fr[:, 127] > 0.5)][:, :128]
    neg_words = fr[::3]
    neg_open = synth_open_palm_diam(200)

    alpha_idx = [i for i, l in enumerate(labels) if len(l) == 1]
    am = np.isin(y, alpha_idx)
    pos = X[am][:, 0, :128]
    pos_y = np.array([al.index(labels[int(c)]) for c in y[am]])

    pn, po, pp = probs_of(sess, neg_words), probs_of(sess, neg_open), probs_of(sess, pos)
    print(f"negatif gerak-bebas: {len(neg_words)} frame | telapak-terbuka: {len(neg_open)} | positif huruf: {len(pos)}")
    print(f"{'conf':>5s} {'margin':>6s} | {'FAR_gerak':>9s} {'FAR_terbuka':>11s} | {'TPR_huruf(in-sample)':>20s}")
    for conf, margin in [(0.80, 0.22), (0.90, 0.30), (0.95, 0.40), (0.97, 0.50)]:
        gn, _ = gate_pass(pn, al, conf, margin)
        go, _ = gate_pass(po, al, conf, margin)
        gp, tp = gate_pass(pp, al, conf, margin)
        tpr = float(np.mean(gp & (tp == pos_y)))
        print(f"{conf:5.2f} {margin:6.2f} | {gn.mean()*100:8.1f}% {go.mean()*100:10.1f}% | {tpr*100:19.1f}%")


if __name__ == "__main__":
    main()
