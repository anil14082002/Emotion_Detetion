"""Step 1: train the emotion CNN.   Usage:  python train.py [--epochs N]"""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import tensorflow as tf

import config
from data import class_weights_from_directory, load_split, make_eval_ds, make_train_ds
from model import build_model


def plot_history(history, path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, key, title in zip(axes, ["loss", "accuracy"], ["Loss", "Accuracy"]):
        ax.plot(history.history[key], "r", label=f"train {key}")
        ax.plot(history.history[f"val_{key}"], "b", label=f"val {key}")
        ax.set_title(title)
        ax.set_xlabel("epoch")
        ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=config.EPOCHS)
    args = parser.parse_args()

    tf.keras.utils.set_random_seed(config.SEED)
    config.OUTPUT_DIR.mkdir(exist_ok=True)

    train_raw = load_split(config.TRAIN_DIR, shuffle=True)
    class_names = train_raw.class_names
    val_raw = load_split(config.VAL_DIR, shuffle=False, class_names=class_names)
    print("Classes:", class_names)

    with open(config.CLASS_NAMES_PATH, "w") as f:
        json.dump(class_names, f)

    class_weight, counts = class_weights_from_directory(config.TRAIN_DIR, class_names)
    print("Train images per class:", dict(zip(class_names, counts.astype(int))))
    print("Class weights:", {class_names[i]: round(w, 2) for i, w in class_weight.items()})

    train_ds = make_train_ds(train_raw)
    val_ds = make_eval_ds(val_raw)

    model = build_model(len(class_names))
    model.summary()

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            str(config.MODEL_PATH), monitor="val_accuracy", mode="max",
            save_best_only=True, verbose=1),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy", mode="max", patience=10,
            restore_best_weights=True, verbose=1),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=4, min_lr=1e-6, verbose=1),
        tf.keras.callbacks.CSVLogger(str(config.OUTPUT_DIR / "training_log.csv")),
    ]

    history = model.fit(
        train_ds, validation_data=val_ds, epochs=args.epochs,
        class_weight=class_weight, callbacks=callbacks, verbose=1,
    )
    plot_history(history, config.OUTPUT_DIR / "training_curves.png")
    print(f"\nBest model saved to {config.MODEL_PATH}")
    print("Next: python evaluate.py   then   python webcam_emotion.py")


if __name__ == "__main__":
    main()
