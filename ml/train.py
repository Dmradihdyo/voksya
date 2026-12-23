"""Training BISINDO BiLSTM / Transformer dengan augmentasi spasial-temporal kuat."""
import argparse
import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import GroupShuffleSplit
from config import SEQ_LEN
from models import BisindoBiLSTM, BisindoTransformer


def augment_sequence(x: np.ndarray) -> np.ndarray:
    x = x.copy()
    scale = np.random.uniform(0.85, 1.15)
    angle = np.deg2rad(np.random.uniform(-15.0, 15.0))
    cos_a, sin_a = np.cos(angle), np.sin(angle)
    noise = np.random.normal(0, 0.02, size=x[:, :126].shape).astype(np.float32)

    pts = x[:, :126].reshape(SEQ_LEN, -1, 3)
    rx = pts[:, :, 0] * cos_a - pts[:, :, 1] * sin_a
    ry = pts[:, :, 0] * sin_a + pts[:, :, 1] * cos_a
    pts[:, :, 0] = rx
    pts[:, :, 1] = ry

    pts = pts * scale
    x[:, :126] = pts.reshape(SEQ_LEN, -1) + noise
    if x.shape[1] >= 134:
        x[:, 128:134] = x[:, 128:134] * scale + np.random.normal(0, 0.03, size=(SEQ_LEN, 6)).astype(np.float32)

    if np.random.rand() < 0.6:
        speed = np.random.uniform(0.75, 1.25)
        new_idx = np.clip(np.round(np.linspace(0, SEQ_LEN - 1, int(SEQ_LEN * speed))), 0, SEQ_LEN - 1).astype(int)
        resampled = x[new_idx]
        fit_idx = np.linspace(0, len(resampled) - 1, SEQ_LEN).astype(int)
        x = resampled[fit_idx]

    return x


class SignDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray, augment: bool = False):
        self.X = X
        self.y = y
        self.augment = augment

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        x = augment_sequence(self.X[idx]) if self.augment else self.X[idx].copy()
        return torch.from_numpy(x), torch.tensor(self.y[idx], dtype=torch.long)


def generate_diam_sequences(X_ref: np.ndarray, count: int) -> np.ndarray:
    """Buat sampel kelas 'diam' khusus fitur tangan (128 fitur)."""
    diam_list = []
    for i in range(count):
        seq = np.zeros((SEQ_LEN, X_ref.shape[2]), dtype=np.float32)
        mode = i % 2
        if mode == 0:
            # Tidak ada tangan sama sekali
            pass
        else:
            # Gerakan acak jari tidak terstruktur (non-BISINDO)
            seq[:, :126] = np.random.normal(0, 0.45, (SEQ_LEN, 126)).astype(np.float32)
            seq[:, 126:128] = 1.0
            if seq.shape[1] >= 134:
                seq[:, 128:134] = np.random.normal(0, 0.2, (SEQ_LEN, 6)).astype(np.float32)
        diam_list.append(seq)
    return np.stack(diam_list, axis=0)


def train(data_path: str, arch: str, epochs: int, batch_size: int, lr: float, out_dir: str):
    data = np.load(data_path, allow_pickle=True)
    X, y, signers = data["X"], data["y"], data["signers"]
    labels = list(data["labels"]) if "labels" in data else [str(i) for i in range(int(y.max()) + 1)]

    # Tambahkan kelas 'diam' jika belum ada di dataset
    if "diam" not in labels:
        diam_idx = len(labels)
        labels.append("diam")
        X_diam = generate_diam_sequences(X, max(len(X) * 2, 60))
        y_diam = np.full(len(X_diam), diam_idx, dtype=np.int64)
        s_diam = np.array(["synth"] * len(X_diam))
        X = np.concatenate([X, X_diam], axis=0)
        y = np.concatenate([y, y_diam], axis=0)
        signers = np.concatenate([signers, s_diam], axis=0)

    num_classes = len(labels)

    real_signers = np.unique(signers[signers != "synth"])
    has_multi_signer_per_class = all(
        len(np.unique(signers[y == c])) >= 2 for c in range(num_classes - 1)
    )
    if len(real_signers) >= 2 and has_multi_signer_per_class:
        gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
        train_idx, val_idx = next(gss.split(X, y, groups=signers))
        X_train, y_train = X[train_idx], y[train_idx]
        X_val, y_val = X[val_idx], y[val_idx]
    else:
        print("Menyeimbangkan jumlah sampel latih per kelas (~48 sampel/kelas)...")
        target_per_class = 48
        X_tr_list, y_tr_list, X_val_list, y_val_list = [], [], [], []
        for cls_idx in range(num_classes):
            cls_X = X[y == cls_idx]
            if len(cls_X) == 0:
                continue
            reps = max(1, target_per_class // len(cls_X))
            X_tr_list.append(np.repeat(cls_X, reps, axis=0))
            y_tr_list.append(np.full(len(cls_X) * reps, cls_idx, dtype=np.int64))
            val_sample = cls_X[:4]
            X_val_list.append(np.stack([augment_sequence(s) for s in np.repeat(val_sample, max(1, 4 // len(val_sample)), axis=0)], axis=0))
            y_val_list.append(np.full(len(X_val_list[-1]), cls_idx, dtype=np.int64))

        X_train = np.concatenate(X_tr_list, axis=0)
        y_train = np.concatenate(y_tr_list, axis=0)
        X_val = np.concatenate(X_val_list, axis=0)
        y_val = np.concatenate(y_val_list, axis=0)

    train_ds = SignDataset(X_train, y_train, augment=True)
    val_ds = SignDataset(X_val, y_val, augment=False)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = (BisindoTransformer(num_classes) if arch == "transformer" else BisindoBiLSTM(num_classes)).to(device)

    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    os.makedirs(out_dir, exist_ok=True)
    np.savez_compressed(os.path.join(out_dir, "val_split.npz"), X=X_val, y=y_val, labels=np.array(labels))

    best_acc = 0.0
    for epoch in range(1, epochs + 1):
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
        scheduler.step()

        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                preds = model(xb).argmax(dim=1)
                correct += int((preds == yb).sum())
                total += len(yb)
        acc = correct / max(1, total)
        if epoch % 10 == 0 or epoch == epochs:
            print(f"[{arch}] Epoch {epoch:02d}/{epochs} | Noisy-Val Acc: {acc:.3f}")
        if acc >= best_acc:
            best_acc = acc
            torch.save(
                {"arch": arch, "labels": labels, "state_dict": model.state_dict()},
                os.path.join(out_dir, "best_model.pt"),
            )

    print(f"[{arch}] Training selesai ({num_classes} kelas). Akurasi validasi terbaik: {best_acc:.3f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/processed/bisindo_dataset.npz")
    parser.add_argument("--arch", choices=["bilstm", "transformer"], default="bilstm")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--out", default="checkpoints")
    args = parser.parse_args()
    train(args.data, args.arch, args.epochs, args.batch_size, args.lr, args.out)
