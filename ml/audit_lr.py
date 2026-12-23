"""Audit menyeluruh titik tangan L dan R di seluruh dataset abjad dan kata."""
import os
import numpy as np


def main():
    npz_path = os.path.join(os.path.dirname(__file__), "data", "processed", "bisindo_dataset.npz")
    d = np.load(npz_path, allow_pickle=True)
    X, y, s, labels = d["X"], d["y"], d["signers"], list(d["labels"])
    print(f"Total sampel: {len(X)}, shape: {X.shape}, kelas: {len(labels)}")

    print("\n=== AUDIT ABJAD (L% / R% / 2H% per huruf di 3 background) ===")
    print(f"{'LBL':3s} {'N':>2s} {'L%':>5s} {'R%':>5s} {'2H%':>5s} | {'b_dot':>7s} {'b_wht':>7s} {'w_wht':>7s}")
    bgs = ["body_dot", "body_white", "wall_white"]
    for idx, lbl in enumerate(labels):
        if len(lbl) != 1:
            continue
        m = y == idx
        Xm = X[m, 0]
        sm = s[m]
        lf = Xm[:, 126] > 0.5
        rf = Xm[:, 127] > 0.5
        both = lf & rf
        bg_info = []
        for bg in bgs:
            bm = sm == bg
            if bm.sum() == 0:
                bg_info.append("  -/-  ")
            else:
                l_c = int((Xm[bm, 126] > 0.5).sum())
                r_c = int((Xm[bm, 127] > 0.5).sum())
                bg_info.append(f"L{l_c}/R{r_c}  ")
        print(f"{lbl:3s} {m.sum():2d} {lf.mean()*100:4.0f}% {rf.mean()*100:4.0f}% {both.mean()*100:4.0f}% | {bg_info[0]:>7s} {bg_info[1]:>7s} {bg_info[2]:>7s}")

    print("\n=== AUDIT KATA (L% / R% / 2H% / drop toggles / lompatan wrist) ===")
    print(f"{'WORD':10s} {'L%':>5s} {'R%':>5s} {'2H%':>5s} {'L_tog':>5s} {'R_tog':>5s} {'maxJumpL':>8s} {'maxJumpR':>8s} {'spanL':>6s} {'spanR':>6s}")
    total_l_tog = 0
    total_r_tog = 0
    for idx, lbl in enumerate(labels):
        if len(lbl) <= 1:
            continue
        m = np.where(y == idx)[0]
        seq = X[m[0]]
        lf = seq[:, 126] > 0.5
        rf = seq[:, 127] > 0.5
        both = lf & rf
        l_tog = int(np.sum(np.abs(np.diff(lf.astype(int)))))
        r_tog = int(np.sum(np.abs(np.diff(rf.astype(int)))))
        total_l_tog += l_tog
        total_r_tog += r_tog
        lj, rj = 0.0, 0.0
        for t in range(1, len(seq)):
            if lf[t] and lf[t - 1]:
                lj = max(lj, float(np.linalg.norm(seq[t, 128:131] - seq[t - 1, 128:131])))
            if rf[t] and rf[t - 1]:
                rj = max(rj, float(np.linalg.norm(seq[t, 131:134] - seq[t - 1, 131:134])))
        span_l = float(np.max(np.ptp(seq[lf, 128:131], axis=0))) if lf.sum() > 1 else 0.0
        span_r = float(np.max(np.ptp(seq[rf, 131:134], axis=0))) if rf.sum() > 1 else 0.0
        print(f"{lbl:10s} {lf.mean()*100:4.0f}% {rf.mean()*100:4.0f}% {both.mean()*100:4.0f}% {l_tog:5d} {r_tog:5d} {lj:8.3f} {rj:8.3f} {span_l:6.3f} {span_r:6.3f}")

    print(f"\nTotal toggle (hilang/muncul tiba-tiba) pada 21 klip penuh: L={total_l_tog}, R={total_r_tog}")


if __name__ == "__main__":
    main()
