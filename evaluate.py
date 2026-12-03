"""Step 2: evaluate the trained model on the test folder.   Usage:  python evaluate.py"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix

import config
from data import load_split, make_eval_ds


def main():
    class_names = json.loads(config.CLASS_NAMES_PATH.read_text())
    model = tf.keras.models.load_model(config.MODEL_PATH)

    test_ds = make_eval_ds(load_split(config.TEST_DIR, shuffle=False, class_names=class_names))
    y_true = np.concatenate([np.argmax(y.numpy(), axis=1) for _, y in test_ds])
    y_pred = np.argmax(model.predict(test_ds, verbose=0), axis=1)

    print(f"Test accuracy: {(y_true == y_pred).mean():.4f}\n")
    report = classification_report(y_true, y_pred, target_names=class_names, digits=3)
    print(report)
    (config.OUTPUT_DIR / "classification_report.txt").write_text(report)

    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(9, 7))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False,
                xticklabels=class_names, yticklabels=class_names)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(config.OUTPUT_DIR / "confusion_matrix.png", dpi=120)
    print(f"Saved confusion matrix to {config.OUTPUT_DIR / 'confusion_matrix.png'}")


if __name__ == "__main__":
    main()
