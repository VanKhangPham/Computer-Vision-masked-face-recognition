"""
Nạp dữ liệu 3 lớp đã cắt mặt (do src/build_mfn_dataset.py tạo) bằng tf.data.

- Train: lấy mẫu cân bằng 3 lớp từ toàn bộ ảnh (repeat vô hạn), trong mỗi lớp
  có trọng số theo nguồn ảnh để ảnh thật và các kiểu đeo sai hiếm không bị lấn át.
  Augmentation mạnh để giảm khoảng cách giữa ảnh FFHQ và ảnh webcam.
- Val/Test: toàn bộ ảnh, không augmentation, kèm sample weight cân bằng lớp
  (val_accuracy khi đó chính là balanced accuracy).

Chuẩn bị dữ liệu: python src/build_mfn_dataset.py
"""
from __future__ import annotations

import csv
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import tensorflow as tf

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from config import CFG, DATA_PROC  # noqa: E402

MANIFEST_NAME = "manifest.csv"

# Tỉ trọng nguồn ảnh bên trong mỗi lớp khi lấy mẫu train.
SOURCE_SHARE = {
    "correct_mask": {"cmfd": 0.6, "real_mask": 0.4},
    "incorrect_mask": {"imfd_mouth_chin": 0.65, "imfd_nose_mouth": 0.35},
    "without_mask": {"real_nomask": 0.5, "imfd_chin": 0.5},
}


def read_manifest(processed_dir: Path = DATA_PROC) -> list[dict]:
    processed_dir = Path(processed_dir)
    manifest = processed_dir / MANIFEST_NAME
    if not manifest.exists():
        raise FileNotFoundError(
            f"Không thấy {manifest}. Hãy chạy: python src/build_mfn_dataset.py"
        )
    rows = []
    with manifest.open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if row["status"] != "ok":
                continue
            row["abs_path"] = str(processed_dir / row["path"])
            row["label"] = CFG.CLASSES.index(row["class"])
            rows.append(row)
    return rows


def load_packed_bytes(rows: list[dict], split: str, processed_dir: Path = DATA_PROC) -> list[bytes]:
    """
    Trả về bytes JPEG của các ảnh trong `rows` (cùng thứ tự).

    Lần đầu: đọc từng file (16 luồng) rồi gom vào 1 file packed_<split>.bin.
    Các lần sau: đọc tuần tự 1 file lớn - nhanh trên ổ HDD, và huấn luyện lấy
    ảnh từ RAM thay vì đọc ngẫu nhiên hàng trăm nghìn file nhỏ.
    """
    processed_dir = Path(processed_dir)
    bin_path = processed_dir / f"packed_{split}.bin"
    idx_path = processed_dir / f"packed_{split}.json"
    wanted = [r["path"] for r in rows]

    if bin_path.exists() and idx_path.exists():
        index = json.loads(idx_path.read_text(encoding="utf-8"))
        if index["paths"] == wanted:
            blob = bin_path.read_bytes()
            offs = index["offsets"]
            return [blob[offs[i]:offs[i + 1]] for i in range(len(wanted))]
        print(f"  packed_{split} không khớp manifest -> đóng gói lại")

    print(f"  Đóng gói {len(rows)} ảnh {split} vào {bin_path.name} ...", flush=True)
    with ThreadPoolExecutor(16) as pool:
        datas = list(pool.map(lambda r: Path(r["abs_path"]).read_bytes(), rows))
    offsets = [0]
    for d in datas:
        offsets.append(offsets[-1] + len(d))
    bin_path.write_bytes(b"".join(datas))
    idx_path.write_text(json.dumps({"paths": wanted, "offsets": offsets}), encoding="utf-8")
    return datas


def _decode(data):
    image = tf.io.decode_jpeg(data, channels=3)
    image = tf.image.resize(image, CFG.IMAGE_SIZE)
    return tf.cast(image, tf.float32) / 255.0


def augment(image):
    """Augmentation cho 1 ảnh float [0,1], kích thước CFG.IMAGE_SIZE."""
    h, w = CFG.IMAGE_SIZE
    image = tf.image.random_flip_left_right(image)

    # Dịch/zoom nhẹ: cắt ngẫu nhiên 80-100% cạnh rồi resize lại (mô phỏng box SSD lệch).
    scale = tf.random.uniform([], 0.8, 1.0)
    ch = tf.cast(tf.cast(h, tf.float32) * scale, tf.int32)
    cw = tf.cast(tf.cast(w, tf.float32) * scale, tf.int32)
    image = tf.image.random_crop(image, tf.stack([ch, cw, 3]))
    image = tf.image.resize(image, (h, w))

    # Ánh sáng / màu.
    image = tf.image.random_brightness(image, 0.2)
    image = tf.image.random_contrast(image, 0.7, 1.3)
    image = tf.image.random_saturation(image, 0.6, 1.4)
    # Đổi màu mạnh (khẩu trang MaskedFace-Net toàn màu xanh y tế -> tránh học "xanh = khẩu trang").
    image = tf.cond(
        tf.random.uniform([]) < 0.3,
        lambda: tf.image.random_hue(image, 0.5),
        lambda: image,
    )
    image = tf.cond(
        tf.random.uniform([]) < 0.1,
        lambda: tf.image.grayscale_to_rgb(tf.image.rgb_to_grayscale(image)),
        lambda: image,
    )
    image = tf.clip_by_value(image, 0.0, 1.0)

    # Độ phân giải thấp (mặt nhỏ / ở xa webcam).
    def _low_res(img):
        side = tf.random.uniform([], 24, 80, dtype=tf.int32)
        img = tf.image.resize(img, tf.stack([side, side]))
        return tf.image.resize(img, (h, w))

    image = tf.cond(tf.random.uniform([]) < 0.3, lambda: _low_res(image), lambda: image)

    # Nén JPEG (chất lượng webcam).
    image = tf.cond(
        tf.random.uniform([]) < 0.3,
        lambda: tf.image.random_jpeg_quality(image, 30, 90),
        lambda: image,
    )
    image = tf.reshape(image, (h, w, 3))
    return tf.clip_by_value(image, 0.0, 1.0)


def _train_dataset(rows: list[dict], datas: list[bytes]) -> tf.data.Dataset:
    groups: dict[tuple[str, str], list[bytes]] = defaultdict(list)
    for r, d in zip(rows, datas):
        groups[(r["class"], r["source"])].append(d)

    datasets, weights = [], []
    n_classes = len(CFG.CLASSES)
    for cls in CFG.CLASSES:
        shares = SOURCE_SHARE[cls]
        present = {s: v for s, v in shares.items() if groups.get((cls, s))}
        total = sum(present.values())
        label = tf.one_hot(CFG.CLASSES.index(cls), n_classes)
        for source, share in present.items():
            items = groups[(cls, source)]
            ds = (
                tf.data.Dataset.from_tensor_slices(items)
                .shuffle(len(items), seed=CFG.RANDOM_SEED, reshuffle_each_iteration=True)
                .repeat()
                .map(lambda d, lb=label: (_decode(d), lb),
                     num_parallel_calls=tf.data.AUTOTUNE)
            )
            datasets.append(ds)
            weights.append((1.0 / n_classes) * share / total)

    ds = tf.data.Dataset.sample_from_datasets(datasets, weights=weights, seed=CFG.RANDOM_SEED)
    ds = ds.map(lambda x, y: (augment(x), y), num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(CFG.BATCH_SIZE, drop_remainder=True).prefetch(tf.data.AUTOTUNE)


def class_balanced_weights(labels: np.ndarray) -> np.ndarray:
    counts = np.bincount(labels, minlength=len(CFG.CLASSES)).astype(np.float64)
    per_class = len(labels) / (len(CFG.CLASSES) * np.maximum(counts, 1))
    return per_class[labels].astype(np.float32)


def _eval_dataset(rows: list[dict], datas: list[bytes]) -> tf.data.Dataset:
    labels = np.array([r["label"] for r in rows], dtype=np.int32)
    weights = class_balanced_weights(labels)
    onehot = np.eye(len(CFG.CLASSES), dtype=np.float32)[labels]
    ds = tf.data.Dataset.from_tensor_slices((datas, onehot, weights))
    ds = ds.map(lambda d, y, w: (_decode(d), y, w), num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(CFG.BATCH_SIZE * 2).prefetch(tf.data.AUTOTUNE)


def create_datasets(processed_dir: Path = DATA_PROC):
    """Trả về (train_ds, val_ds, test_ds, info) với info chứa các dòng manifest theo split."""
    rows = read_manifest(processed_dir)
    by_split = {s: [r for r in rows if r["split"] == s] for s in ("train", "val", "test")}
    for split, items in by_split.items():
        if not items:
            raise ValueError(f"Split '{split}' rỗng trong {processed_dir}")

    print("\nDỮ LIỆU (ảnh đã cắt mặt thành công)")
    print("-" * 50)
    for split, items in by_split.items():
        counts = Counter(r["class"] for r in items)
        detail = ", ".join(f"{c}={counts[c]}" for c in CFG.CLASSES)
        print(f"  {split:5s}: {len(items):6d}  ({detail})")

    datas = {}
    for s, items in list(by_split.items()):
        raw = load_packed_bytes(items, s, processed_dir)
        # Bỏ file JPEG ghi dở (thiếu marker kết thúc FFD9) để tf.data không lỗi giữa chừng.
        keep = [i for i, d in enumerate(raw) if d.rstrip(b"\x00").endswith(b"\xff\xd9")]
        if len(keep) != len(raw):
            print(f"  {s}: bỏ {len(raw) - len(keep)} ảnh hỏng")
        by_split[s] = [items[i] for i in keep]
        datas[s] = [raw[i] for i in keep]
    return (
        _train_dataset(by_split["train"], datas["train"]),
        _eval_dataset(by_split["val"], datas["val"]),
        _eval_dataset(by_split["test"], datas["test"]),
        by_split,
    )


if __name__ == "__main__":
    train_ds, val_ds, test_ds, info = create_datasets()
    x, y = next(iter(train_ds))
    print("Batch:", x.shape, y.shape, float(tf.reduce_min(x)), float(tf.reduce_max(x)))
    print("Phân bố lớp trong 1 batch:", np.bincount(np.argmax(y, 1), minlength=3))
