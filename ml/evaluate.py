"""Evaluasi Akurasi, Macro-F1, Confusion Matrix, dan Penolakan Confidence Rendah."""
import argparse
import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from config import CONFIDENCE_ACCEPT
from models import BisindoBiLSTM, BisindoTransformer


def evaluate(ckpt_path: str, val_path: str):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    arch = ckpt.get("arch", "bilstm")
    data = np.load(val_path, allow_pickle=True)
    labels = ckpt.get("labels") or list(data["labels"])
    num_classes = len(labels)

    model = BisindoTransformer(num_classes) if arch == "transformer" else BisindoBiLSTM(num_classes)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    X = torch.from_numpy(data["X"])
    y_true = data["y"]

    with torch.no_grad():
        logits = model(X)
        probs = torch.softmax(logits, dim=1)
        confs, y_pred = probs.max(dim=1)

    acc = accuracy_score(y_true, y_pred.numpy())
    macro_f1 = f1_score(y_true, y_pred.numpy(), average="macro", zero_division=0)
    rejected_pct = float((confs.numpy() < CONFIDENCE_ACCEPT).mean() * 100.0)

    print(f"Arsitektur : {arch} ({num_classes} kelas)")
    print(f"Akurasi    : {acc * 100:.2f}%")
    print(f"Macro-F1   : {macro_f1:.3f}")
    print(f"Penolakan (<{CONFIDENCE_ACCEPT:.2f}): {rejected_pct:.1f}%")
    print("Confusion Matrix shape:", confusion_matrix(y_true, y_pred.numpy()).shape)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", default="checkpoints/best_model.pt")
    parser.add_argument("--val", default="checkpoints/val_split.npz")
    args = parser.parse_args()
    evaluate(args.ckpt, args.val)
