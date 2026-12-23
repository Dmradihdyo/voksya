"""Rekam klip video ±2 detik per kata untuk dataset BISINDO."""
import argparse
import os
import time
import cv2
from config import VOCABULARY


def record_clips(word: str, signer: str, num_clips: int, duration_sec: float, out_dir: str):
    if word not in VOCABULARY:
        print(f"Peringatan: '{word}' belum ada di VOCABULARY ({VOCABULARY}).")

    target_dir = os.path.join(out_dir, word)
    os.makedirs(target_dir, exist_ok=True)

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    fps = 20.0

    print(f"Siap merekam {num_clips} klip untuk kata='{word}', peraga='{signer}'.")
    print("Tekan [SPASI] untuk mulai rekam 1 klip, atau [Q] untuk keluar.")

    clip_idx = 1
    while clip_idx <= num_clips:
        ret, frame = cap.read()
        if not ret:
            break
        preview = cv2.flip(frame, 1)
        cv2.putText(
            preview,
            f"Kata: {word} | Klip {clip_idx}/{num_clips} | [SPASI]=Rekam [Q]=Keluar",
            (12, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 180),
            2,
        )
        cv2.imshow("VOKSYA Recorder", preview)
        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break
        if key == ord(" "):
            filename = f"{signer}_{word}_{int(time.time())}_{clip_idx}.mp4"
            filepath = os.path.join(target_dir, filename)
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(filepath, fourcc, fps, (640, 480))

            start = time.time()
            while time.time() - start < duration_sec:
                ret_r, frame_r = cap.read()
                if not ret_r:
                    break
                writer.write(frame_r)
                disp = cv2.flip(frame_r, 1)
                cv2.circle(disp, (30, 60), 10, (0, 0, 255), -1)
                cv2.putText(disp, "MEREKAM...", (48, 66), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                cv2.imshow("VOKSYA Recorder", disp)
                cv2.waitKey(1)

            writer.release()
            print(f"Tersimpan: {filepath}")
            clip_idx += 1

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--word", required=True, help="Kata BISINDO")
    parser.add_argument("--signer", required=True, help="ID peraga (mis. p01)")
    parser.add_argument("--clips", type=int, default=10, help="Jumlah klip")
    parser.add_argument("--duration", type=float, default=2.0, help="Durasi per klip (detik)")
    parser.add_argument("--out", default="data/raw_videos", help="Folder output")
    args = parser.parse_args()
    record_clips(args.word, args.signer, args.clips, args.duration, args.out)
