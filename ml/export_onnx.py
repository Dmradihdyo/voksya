"""Ekspor model PyTorch BISINDO ke 1 file ONNX utuh untuk browser (ONNX Runtime Web)."""
import argparse
import json
import os
import onnx
import torch
from config import SEQ_LEN, NUM_FEATURES
from models import BisindoBiLSTM, BisindoTransformer


def export_to_onnx(ckpt_path: str, out_onnx: str, out_labels: str):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    arch = ckpt.get("arch", "bilstm")
    labels = ckpt.get("labels")
    num_classes = len(labels)

    model = BisindoTransformer(num_classes) if arch == "transformer" else BisindoBiLSTM(num_classes)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    os.makedirs(os.path.dirname(out_onnx), exist_ok=True)
    dummy = torch.randn(1, SEQ_LEN, NUM_FEATURES, dtype=torch.float32)

    # Hapus file .onnx.data lama jika ada
    ext_data = out_onnx + ".data"
    if os.path.exists(ext_data):
        os.remove(ext_data)

    torch.onnx.export(
        model,
        dummy,
        out_onnx,
        export_params=True,
        opset_version=17,
        dynamo=False,
        input_names=["landmarks"],
        output_names=["logits"],
        dynamic_axes={"landmarks": {0: "batch"}, "logits": {0: "batch"}},
    )

    # Pastikan seluruh weight tertanam di 1 file .onnx (tanpa external data)
    onnx_model = onnx.load(out_onnx, load_external_data=True)
    onnx.save_model(onnx_model, out_onnx, save_as_external_data=False)
    if os.path.exists(ext_data):
        os.remove(ext_data)

    with open(out_labels, "w", encoding="utf-8") as f:
        json.dump(labels, f, ensure_ascii=False, indent=2)

    size_kb = os.path.getsize(out_onnx) / 1024.0
    print(f"Berhasil ekspor ONNX tunggal ({num_classes} kelas, {size_kb:.1f} KB) -> {out_onnx}")
    print(f"Daftar label tersimpan -> {out_labels}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", default="checkpoints/best_model.pt")
    parser.add_argument("--out", default="../UI/models/bisindo_bilstm.onnx")
    parser.add_argument("--labels", default="../UI/models/labels.json")
    args = parser.parse_args()
    export_to_onnx(args.ckpt, args.out, args.labels)
