"""
Xây dựng bộ dữ liệu 3 lớp (correct_mask / incorrect_mask / without_mask).

Nguồn ảnh:
  - CMFD, CMFD1 (MaskedFace-Net, đeo đúng)          -> correct_mask   (source: cmfd)
  - IMFD, IMFD1 *_Mask_Mouth_Chin (hở mũi)          -> incorrect_mask (source: imfd_mouth_chin)
  - IMFD, IMFD1 *_Mask_Nose_Mouth (hở cằm)          -> incorrect_mask (source: imfd_nose_mouth)
  - IMFD, IMFD1 *_Mask_Chin (khẩu trang dưới cằm)   -> without_mask   (source: imfd_chin)
  - data/raw/with_mask (ảnh thật)                    -> correct_mask   (source: real_mask)
  - data/raw/without_mask (ảnh thật)                 -> without_mask   (source: real_nomask)

Ảnh thật được cắt mặt bằng chính bộ dò SSD dùng trong app (cùng padding).
Ảnh MaskedFace-Net (FFHQ đã căn chỉnh) dùng khung cố định = khung SSD trung vị
+ jitter theo phân bố đo được (SSD bắt được 99-100% các ảnh này, khung gần như
không đổi), nhanh hơn nhiều trên CPU. Sau đó resize về CFG.IMAGE_SIZE và lưu vào DATA_PROC/<split>/<class>/<source>__<name>.jpg.

Chia train/val/test:
  - Ảnh MaskedFace-Net chia theo mã FFHQ (số đầu tên file), để cùng một người
    (vd. 00001_Mask.jpg và 00001_Mask_Chin.jpg) luôn nằm chung một tập.
  - Ảnh thật chia theo hash tên file (ổn định giữa các lần chạy).

Có thể chạy lại: ảnh đã cắt sẽ được bỏ qua. Kết quả ghi vào manifest.csv.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import os
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

import config  # noqa: E402
from config import CFG  # noqa: E402

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
MANIFEST_NAME = "manifest.csv"

IMFD_SUFFIXES = {
    "_Mask_Mouth_Chin": ("incorrect_mask", "imfd_mouth_chin"),
    "_Mask_Nose_Mouth": ("incorrect_mask", "imfd_nose_mouth"),
    "_Mask_Chin": ("without_mask", "imfd_chin"),
}


def split_for_key(key: int) -> str:
    """80/10/10 theo key ổn định."""
    bucket = key % 10
    if bucket == 0:
        return "test"
    if bucket == 1:
        return "val"
    return "train"


def _stable_hash(text: str) -> int:
    return int(hashlib.md5(text.encode("utf-8")).hexdigest()[:8], 16)


def _iter_images(folder: Path):
    for root, _, files in os.walk(folder):
        for name in files:
            if Path(name).suffix.lower() in IMAGE_EXTS:
                yield Path(root) / name


def collect_entries() -> list[dict]:
    entries: list[dict] = []

    for folder in config.MFN_CORRECT_DIRS:
        for path in _iter_images(folder):
            stem = path.stem
            if not stem.endswith("_Mask"):
                continue
            ffhq_id = int(stem.split("_")[0])
            entries.append(dict(src=path, cls="correct_mask", source="cmfd",
                                split=split_for_key(ffhq_id), mfn=True))

    for folder in config.MFN_INCORRECT_DIRS:
        for path in _iter_images(folder):
            stem = path.stem
            ffhq_id_text, _, _ = stem.partition("_")
            match = None
            # Kiểm tra hậu tố dài trước để "_Mask_Chin" không nuốt "_Mask_Mouth_Chin".
            for suffix in sorted(IMFD_SUFFIXES, key=len, reverse=True):
                if stem.endswith(suffix):
                    match = IMFD_SUFFIXES[suffix]
                    break
            if match is None:
                continue
            cls, source = match
            entries.append(dict(src=path, cls=cls, source=source,
                                split=split_for_key(int(ffhq_id_text)), mfn=True))

    real_sources = {"with_mask": ("correct_mask", "real_mask"),
                    "without_mask": ("without_mask", "real_nomask")}
    for folder_name, (cls, source) in real_sources.items():
        folder = config.DATA_RAW / folder_name
        if not folder.exists():
            continue
        for path in _iter_images(folder):
            entries.append(dict(src=path, cls=cls, source=source,
                                split=split_for_key(_stable_hash(path.name)), mfn=False))

    for e in entries:
        e["dst"] = config.DATA_PROC / e["split"] / e["cls"] / f"{e['source']}__{e['src'].stem}.jpg"
    return entries


_face_net = None


def _init_worker():
    global _face_net
    cv2.setNumThreads(1)
    from src.vision_utils import load_face_detector
    _face_net = load_face_detector()


def _process(item: tuple[dict, bytes | None]) -> tuple[str, str]:
    """Nhận (entry, bytes ảnh đã đọc sẵn). Trả về (đường dẫn đích, trạng thái)."""
    from src.vision_utils import crop_face, detect_faces

    entry, data = item
    dst: Path = entry["dst"]
    if not data:
        return str(dst), "invalid"

    if entry["mfn"]:
        # FFHQ đã căn chỉnh -> không cần SSD; giải mã 1/4 (256px) và cắt khung cố định có jitter.
        image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_REDUCED_COLOR_4)
        if image is None:
            return str(dst), "invalid"
        face = _mfn_crop(image, entry["src"].name)
        return _save(face, dst)

    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        return str(dst), "invalid"

    faces = detect_faces(image, _face_net, confidence_threshold=CFG.DATA_FACE_CONFIDENCE)
    if not faces:
        return str(dst), "no_face"

    face_box = max(faces, key=lambda f: (f[2] - f[0]) * (f[3] - f[1]))
    face = crop_face(image, face_box, padding_ratio=CFG.FACE_PADDING_RATIO)
    if face is None or face.size == 0:
        return str(dst), "no_face"

    return _save(face, dst)


# Khung SSD (đã cộng FACE_PADDING_RATIO) đo trên 240 ảnh MaskedFace-Net, theo tỉ lệ ảnh:
# trung vị và độ lệch chuẩn của (x1, y1, x2, y2). Giống nhau giữa đeo đúng / đeo sai / dưới cằm.
MFN_BOX_MEDIAN = np.array([0.122, 0.036, 0.876, 0.998])
MFN_BOX_STD = np.array([0.056, 0.033, 0.053, 0.011])


def _mfn_crop(image: np.ndarray, name: str) -> np.ndarray:
    """Cắt khung cố định + jitter (seed theo tên file) để mô phỏng độ dao động của SSD."""
    h, w = image.shape[:2]
    rng = np.random.default_rng(_stable_hash(name))
    box = MFN_BOX_MEDIAN + rng.normal(0.0, 1.0, 4) * MFN_BOX_STD
    box = np.clip(box, 0.0, 1.0)
    x1, x2 = sorted((int(box[0] * w), int(box[2] * w)))
    y1, y2 = sorted((int(box[1] * h), int(box[3] * h)))
    if x2 - x1 < w // 3 or y2 - y1 < h // 3:  # jitter quá lớn -> dùng trung vị
        x1, y1, x2, y2 = (MFN_BOX_MEDIAN * [w, h, w, h]).astype(int)
    return image[y1:y2, x1:x2]


def _save(face: np.ndarray, dst: Path) -> tuple[str, str]:
    face = cv2.resize(face, CFG.IMAGE_SIZE, interpolation=cv2.INTER_AREA)
    dst.parent.mkdir(parents=True, exist_ok=True)
    ok = cv2.imwrite(str(dst), face, [cv2.IMWRITE_JPEG_QUALITY, 95])
    return str(dst), "ok" if ok else "write_error"


def _read_one(entry: dict) -> tuple[dict, bytes | None]:
    try:
        return entry, entry["src"].read_bytes()
    except OSError:
        return entry, None


_io_pool = ThreadPoolExecutor(16)


def _read_batch(batch: list[dict]) -> list[tuple[dict, bytes | None]]:
    """
    Đọc file bằng 16 luồng I/O: trên ổ HDD, nhiều yêu cầu đọc cùng lúc cho phép ổ
    sắp xếp lại thứ tự seek (NCQ), nhanh hơn ~3 lần so với đọc từng file một.
    """
    return list(_io_pool.map(_read_one, batch))


def main() -> None:
    parser = argparse.ArgumentParser(description="Build 3-class mask dataset")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, default=0, help="Chỉ xử lý N ảnh đầu (để thử)")
    args = parser.parse_args()

    t0 = time.time()
    entries = sorted(collect_entries(), key=lambda e: str(e["src"]))
    if args.limit:
        entries = entries[: args.limit]
    print(f"Tổng ảnh nguồn: {len(entries)}", flush=True)
    for (split, cls, source), n in sorted(Counter((e["split"], e["cls"], e["source"]) for e in entries).items()):
        print(f"  {split:5s} {cls:15s} {source:16s} {n}")

    statuses: dict[str, str] = {}
    todo = []
    for e in entries:
        if e["dst"].exists():
            statuses[str(e["dst"])] = "ok"
        else:
            todo.append(e)
    print(f"Đã có sẵn: {len(statuses)} | Cần xử lý: {len(todo)}", flush=True)

    batch_size = 512
    batches = [todo[i:i + batch_size] for i in range(0, len(todo), batch_size)]
    done = 0
    t1 = time.time()
    with Pool(args.workers, initializer=_init_worker) as pool, ThreadPoolExecutor(1) as reader:
        future = reader.submit(_read_batch, batches[0]) if batches else None
        for i in range(len(batches)):
            items = future.result()
            if i + 1 < len(batches):
                future = reader.submit(_read_batch, batches[i + 1])  # đọc batch sau trong lúc xử lý
            for dst, status in pool.map(_process, items, chunksize=16):
                statuses[dst] = status
            done += len(items)
            if (i + 1) % 4 == 0 or i + 1 == len(batches):
                rate = done / (time.time() - t1)
                eta = (len(todo) - done) / max(rate, 1e-6) / 60
                print(f"  {done}/{len(todo)}  {rate:.0f} ảnh/s  còn ~{eta:.0f} phút", flush=True)

    manifest = config.DATA_PROC / MANIFEST_NAME
    with manifest.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["path", "class", "source", "split", "status", "original"])
        for e in entries:
            status = statuses[str(e["dst"])]
            rel = e["dst"].relative_to(config.DATA_PROC).as_posix()
            writer.writerow([rel, e["cls"], e["source"], e["split"], status, str(e["src"])])

    print("\nKết quả cắt mặt (ok / tổng) theo nguồn:")
    by_source = Counter(e["source"] for e in entries)
    ok_source = Counter(e["source"] for e in entries if statuses[str(e["dst"])] == "ok")
    for source in sorted(by_source):
        print(f"  {source:16s} {ok_source[source]}/{by_source[source]}")
    print(f"\nManifest: {manifest}")
    print(f"Thời gian: {(time.time() - t0) / 60:.1f} phút")


if __name__ == "__main__":
    main()
