"""
Đo tốc độ pipeline realtime (dò mặt SSD + phân loại khẩu trang) trên CPU.

Không cần webcam: ghép ảnh mặt thật từ data/raw vào khung hình 1280x720
(đúng độ phân giải CFG.CAMERA_WIDTH x CAMERA_HEIGHT của app) rồi chạy y như vòng lặp webcam.

Chạy: python src/benchmark_realtime.py [--faces 1 3 5] [--frames 100]
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import CFG, DATA_RAW, LOGS_DIR  # noqa: E402
from src.app import load_mask_model, predict_masks  # noqa: E402
from src.vision_utils import (  # noqa: E402
    TemporalSmoother,
    configure_output_encoding,
    detect_faces,
    load_face_detector,
)

configure_output_encoding()


def make_frame(n_faces: int, rng: random.Random) -> np.ndarray:
    w, h = CFG.CAMERA_WIDTH, CFG.CAMERA_HEIGHT
    frame = np.full((h, w, 3), 90, dtype=np.uint8)
    pool = sorted((DATA_RAW / "with_mask").glob("*.jpg")) + sorted((DATA_RAW / "without_mask").glob("*.jpg"))
    slot_w = w // max(n_faces, 1)
    for i in range(n_faces):
        img = cv2.imread(str(rng.choice(pool)))
        side = min(slot_w - 20, 360)
        img = cv2.resize(img, (side, int(side * img.shape[0] / img.shape[1])))
        img = img[: h - 40]
        y = (h - img.shape[0]) // 2
        x = i * slot_w + 10
        frame[y:y + img.shape[0], x:x + img.shape[1]] = img
    return frame


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--faces", type=int, nargs="+", default=[1, 3, 5])
    parser.add_argument("--frames", type=int, default=100)
    args = parser.parse_args()

    face_net = load_face_detector()
    model = load_mask_model()
    rng = random.Random(0)

    # Thời gian riêng của bộ phân loại (1 khuôn mặt).
    x = np.random.rand(1, *CFG.IMAGE_SIZE, 3).astype(np.float32)
    for _ in range(10):
        model.predict(x)
    t = time.perf_counter()
    for _ in range(100):
        model.predict(x)
    clf_ms = (time.perf_counter() - t) / 100 * 1000
    print(f"\nPhân loại 1 khuôn mặt: {clf_ms:.1f} ms")

    results = {"classifier_ms_per_face": round(clf_ms, 2), "frame_size": [CFG.CAMERA_WIDTH, CFG.CAMERA_HEIGHT]}
    for n in args.faces:
        frames = [make_frame(n, rng) for _ in range(10)]
        smoother = TemporalSmoother(CFG.SMOOTHING_ALPHA, CFG.TRACK_MAX_DISTANCE, CFG.TRACK_TTL)
        times, detected = [], []
        for i in range(args.frames + 5):
            frame = frames[i % len(frames)].copy()
            t = time.perf_counter()
            faces = detect_faces(frame, face_net)
            predict_masks(frame, faces, model, smoother=smoother)
            if i >= 5:  # bỏ vài frame khởi động
                times.append(time.perf_counter() - t)
                detected.append(len(faces))
        ms = np.array(times) * 1000
        fps = 1000 / ms.mean()
        print(f"{n} khuôn mặt/frame: trung bình {ms.mean():.1f} ms, p95 {np.percentile(ms, 95):.1f} ms "
              f"-> {fps:.1f} FPS (mặt dò được TB {np.mean(detected):.1f})")
        results[f"{n}_faces"] = {"mean_ms": round(float(ms.mean()), 1),
                                 "p95_ms": round(float(np.percentile(ms, 95)), 1),
                                 "fps": round(float(fps), 1)}

    out = LOGS_DIR / "realtime_benchmark.json"
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    main()
