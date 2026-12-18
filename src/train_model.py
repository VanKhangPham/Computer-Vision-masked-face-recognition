"""
Huấn luyện bộ phân loại khẩu trang 3 lớp: correct_mask / incorrect_mask / without_mask.

MobileNetV2 (ImageNet) đầu vào CFG.IMAGE_SIZE, 2 giai đoạn:
  1) Đóng băng backbone, train head.
  2) Mở khóa backbone từ layer CFG.FINE_TUNE_AT, fine-tune với LR nhỏ.

Mô hình nhận ảnh RGB float [0,1] (giống prepare_classifier_input trong app);
bước chuẩn hóa về [-1,1] của MobileNetV2 nằm sẵn trong mô hình.

Chạy: python src/train_model.py
"""
import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import seaborn as sns  # noqa: E402
import tensorflow as tf  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    auc,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    roc_curve,
)
from tensorflow.keras import layers  # noqa: E402
from tensorflow.keras.applications import MobileNetV2  # noqa: E402
from tensorflow.keras.callbacks import (  # noqa: E402
    CSVLogger,
    EarlyStopping,
    ModelCheckpoint,
    ReduceLROnPlateau,
)
from tensorflow.keras.models import Model  # noqa: E402
from tensorflow.keras.optimizers import Adam  # noqa: E402

for _stream in (getattr(sys, "stdout", None), getattr(sys, "stderr", None)):
    if hasattr(_stream, "reconfigure"):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import CFG, DATA_PROC, LOGS_DIR, MODELS_DIR, PLOTS_DIR  # noqa: E402
from src.data_preparation import create_datasets  # noqa: E402

DISPLAY_NAMES = {
    "correct_mask": "Đeo đúng",
    "incorrect_mask": "Đeo sai",
    "without_mask": "Không đeo",
}


def build_model() -> tuple[Model, Model]:
    print("\nBUILD MODEL")
    print("-" * 50)
    print(f"Backbone : {CFG.BACKBONE}")
    print(f"Input    : {CFG.IMAGE_SIZE[0]}x{CFG.IMAGE_SIZE[1]}x3 (RGB, [0,1])")
    print(f"Classes  : {CFG.CLASSES}")

    inputs = layers.Input(shape=(*CFG.IMAGE_SIZE, 3), name="image")
    x = layers.Rescaling(2.0, offset=-1.0, name="to_mobilenet_range")(inputs)
    base = MobileNetV2(
        weights=CFG.PRETRAINED_WEIGHTS,
        include_top=False,
        input_shape=(*CFG.IMAGE_SIZE, 3),
    )
    base.trainable = False
    # training=False: BatchNorm của backbone luôn ở chế độ suy luận (ổn định khi fine-tune).
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(CFG.DROPOUT)(x)
    outputs = layers.Dense(len(CFG.CLASSES), activation="softmax", name="mask_status")(x)
    model = Model(inputs, outputs, name="mask_classifier")

    print(f"Total params   : {model.count_params():,}")
    return model, base


def _compile(model: Model, lr: float) -> Model:
    model.compile(
        optimizer=Adam(learning_rate=lr),
        loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=CFG.LABEL_SMOOTHING),
        weighted_metrics=["accuracy"],
    )
    return model


def _callbacks(phase: int) -> list:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    return [
        ModelCheckpoint(
            filepath=str(MODELS_DIR / f"best_phase{phase}.keras"),
            monitor="val_loss",
            save_best_only=True,
            verbose=1,
        ),
        EarlyStopping(
            monitor="val_loss",
            patience=CFG.EARLY_STOP_PATIENCE,
            restore_best_weights=True,
            verbose=1,
        ),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-7, verbose=1),
        CSVLogger(str(LOGS_DIR / f"train_phase{phase}.csv")),
    ]


def train_phase1(model, base, train_ds, val_ds, epochs: int):
    print("\n" + "=" * 50)
    print(f"PHASE 1: TRAIN HEAD | LR = {CFG.INIT_LR} | Epochs = {epochs}")
    print("=" * 50)
    base.trainable = False
    _compile(model, CFG.INIT_LR)
    return model.fit(
        train_ds,
        steps_per_epoch=CFG.STEPS_PER_EPOCH,
        validation_data=val_ds,
        epochs=epochs,
        callbacks=_callbacks(1),
        verbose=2,
    )


def train_phase2(model, base, train_ds, val_ds, epochs: int):
    print("\n" + "=" * 50)
    print(f"PHASE 2: FINE-TUNE từ layer {CFG.FINE_TUNE_AT} | LR = {CFG.FINE_TUNE_LR} | Epochs = {epochs}")
    print("=" * 50)
    base.trainable = True
    for layer in base.layers[: CFG.FINE_TUNE_AT]:
        layer.trainable = False
    for layer in base.layers:
        if isinstance(layer, layers.BatchNormalization):
            layer.trainable = False
    n_trainable = sum(1 for layer in base.layers if layer.trainable)
    print(f"Backbone trainable layers: {n_trainable}/{len(base.layers)}")
    _compile(model, CFG.FINE_TUNE_LR)
    return model.fit(
        train_ds,
        steps_per_epoch=CFG.STEPS_PER_EPOCH,
        validation_data=val_ds,
        epochs=epochs,
        callbacks=_callbacks(2),
        verbose=2,
    )


def evaluate_model(model: Model, test_ds, test_rows: list[dict]) -> dict:
    print("\n" + "=" * 50)
    print("EVALUATE ON TEST SET")
    print("=" * 50)

    probs = model.predict(test_ds.map(lambda x, y, w: x), verbose=0)
    y_true = np.array([r["label"] for r in test_rows])
    y_pred = np.argmax(probs, axis=1)
    names = list(CFG.CLASSES)

    acc = float(np.mean(y_true == y_pred))
    bal_acc = float(balanced_accuracy_score(y_true, y_pred))
    report = classification_report(y_true, y_pred, target_names=names, digits=4, output_dict=True)

    print(f"Số ảnh test       : {len(y_true)}")
    print(f"Accuracy          : {acc * 100:.2f}%")
    print(f"Balanced accuracy : {bal_acc * 100:.2f}%")
    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, target_names=names, digits=4))

    by_source = defaultdict(lambda: [0, 0])
    for r, p in zip(test_rows, y_pred):
        by_source[r["source"]][0] += int(p == r["label"])
        by_source[r["source"]][1] += 1
    print("Accuracy theo nguồn ảnh:")
    source_acc = {}
    for source, (ok, total) in sorted(by_source.items()):
        source_acc[source] = {"accuracy": ok / total, "n": total}
        print(f"  {source:16s} {ok / total * 100:6.2f}%  ({ok}/{total})")

    return {
        "accuracy": acc,
        "balanced_accuracy": bal_acc,
        "report": report,
        "by_source": source_acc,
        "y_true": y_true,
        "y_pred": y_pred,
        "y_prob": probs,
        "class_names": names,
    }


def plot_training_history(histories: list) -> None:
    merged = defaultdict(list)
    for h in histories:
        for k in ("loss", "val_loss", "accuracy", "val_accuracy"):
            merged[k] += h.history.get(k, [])
    split = len(histories[0].history["loss"])
    epochs = range(1, len(merged["loss"]) + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Training History", fontsize=14, fontweight="bold")
    ax1.plot(epochs, merged["loss"], "b-o", ms=3, label="Train")
    ax1.plot(epochs, merged["val_loss"], "r-o", ms=3, label="Val")
    ax2.plot(epochs, [a * 100 for a in merged["accuracy"]], "b-o", ms=3, label="Train")
    ax2.plot(epochs, [a * 100 for a in merged["val_accuracy"]], "r-o", ms=3, label="Val (balanced)")
    for ax in (ax1, ax2):
        if len(histories) > 1:
            ax.axvline(split + 0.5, color="#aaa", ls="--", lw=1, label="Fine-tune")
        ax.grid(alpha=0.3)
        ax.legend()
    ax1.set(title="Loss", xlabel="Epoch", ylabel="Loss")
    ax2.set(title="Accuracy", xlabel="Epoch", ylabel="Accuracy (%)")
    plt.tight_layout()
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    path = PLOTS_DIR / "training_history.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {path}")


def plot_confusion_matrix(results: dict) -> None:
    cm = confusion_matrix(results["y_true"], results["y_pred"], labels=range(len(CFG.CLASSES)))
    cm_norm = cm.astype("float") / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Confusion Matrix (test)", fontsize=14, fontweight="bold")
    kw = dict(annot=True, cmap="Blues", xticklabels=results["class_names"],
              yticklabels=results["class_names"])
    sns.heatmap(cm, fmt="d", ax=ax1, **kw)
    sns.heatmap(cm_norm, fmt=".2%", ax=ax2, **kw)
    for ax, title in zip([ax1, ax2], ["Count", "Ratio"]):
        ax.set(title=title, ylabel="Actual", xlabel="Predicted")
    plt.tight_layout()
    path = PLOTS_DIR / "confusion_matrix.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {path}")


def plot_roc_curve(results: dict) -> None:
    n = len(results["class_names"])
    y_bin = np.eye(n)[results["y_true"]]
    plt.figure(figsize=(7, 5))
    for i, (name, color) in enumerate(zip(results["class_names"], ["#2ecc71", "#f39c12", "#e74c3c"])):
        fpr, tpr, _ = roc_curve(y_bin[:, i], results["y_prob"][:, i])
        plt.plot(fpr, tpr, color=color, lw=2, label=f"{name} (AUC = {auc(fpr, tpr):.4f})")
    plt.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.4)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve (one-vs-rest, test)")
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    path = PLOTS_DIR / "roc_curve.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {path}")


def plot_error_samples(results: dict, test_rows: list[dict], n: int = 16) -> None:
    """Lưu một lưới ảnh bị dự đoán sai để phân tích lỗi."""
    wrong = np.where(results["y_true"] != results["y_pred"])[0]
    if len(wrong) == 0:
        return
    rng = np.random.default_rng(CFG.RANDOM_SEED)
    picks = rng.choice(wrong, size=min(n, len(wrong)), replace=False)
    cols = 8
    rows_n = int(np.ceil(len(picks) / cols))
    fig, axes = plt.subplots(rows_n, cols, figsize=(cols * 2, rows_n * 2.4))
    for ax in np.atleast_1d(axes).flat:
        ax.axis("off")
    for ax, idx in zip(np.atleast_1d(axes).flat, picks):
        img = plt.imread(test_rows[idx]["abs_path"])
        ax.imshow(img)
        true = CFG.CLASSES[results["y_true"][idx]].split("_")[0]
        pred = CFG.CLASSES[results["y_pred"][idx]].split("_")[0]
        ax.set_title(f"T:{true}\nP:{pred} ({test_rows[idx]['source']})", fontsize=7, color="red")
    plt.tight_layout()
    path = PLOTS_DIR / "error_samples.png"
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"Saved: {path}")


def main():
    parser = argparse.ArgumentParser(description="Train 3-class mask classifier")
    parser.add_argument("--data", default=str(DATA_PROC))
    parser.add_argument("--epochs1", type=int, default=CFG.EPOCHS_PHASE1)
    parser.add_argument("--epochs2", type=int, default=CFG.EPOCHS_PHASE2)
    parser.add_argument("--steps", type=int, default=CFG.STEPS_PER_EPOCH)
    parser.add_argument("--no-finetune", action="store_true")
    args = parser.parse_args()
    CFG.STEPS_PER_EPOCH = args.steps

    t0 = time.time()
    tf.keras.utils.set_random_seed(CFG.RANDOM_SEED)
    train_ds, val_ds, test_ds, rows = create_datasets(Path(args.data))
    model, base = build_model()

    histories = [train_phase1(model, base, train_ds, val_ds, args.epochs1)]
    if not args.no_finetune:
        histories.append(train_phase2(model, base, train_ds, val_ds, args.epochs2))
    train_minutes = (time.time() - t0) / 60

    plot_training_history(histories)
    results = evaluate_model(model, test_ds, rows["test"])
    plot_confusion_matrix(results)
    plot_roc_curve(results)
    plot_error_samples(results, rows["test"])

    final_path = MODELS_DIR / "mask_detector_final.keras"
    model.save(str(final_path))
    print(f"\nSaved final model: {final_path}")

    epochs_run = sum(len(h.history["loss"]) for h in histories)
    summary = {
        "classes": CFG.CLASSES,
        "image_size": list(CFG.IMAGE_SIZE),
        "unique_images": {s: len(v) for s, v in rows.items()},
        "unique_images_per_class": {
            s: dict(Counter(r["class"] for r in v)) for s, v in rows.items()
        },
        "train_samples_seen": epochs_run * CFG.STEPS_PER_EPOCH * CFG.BATCH_SIZE,
        "epochs_run": epochs_run,
        "train_minutes": round(train_minutes, 1),
        "test_accuracy": results["accuracy"],
        "test_balanced_accuracy": results["balanced_accuracy"],
        "test_report": results["report"],
        "test_accuracy_by_source": results["by_source"],
    }
    out = LOGS_DIR / "train_summary.json"
    out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved: {out}")
    print(f"\nTổng thời gian: {train_minutes:.1f} phút")


if __name__ == "__main__":
    main()
