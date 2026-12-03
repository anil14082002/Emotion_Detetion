"""Dataset loading helpers (folder-per-class images -> tf.data pipelines)."""
import numpy as np
import tensorflow as tf

import config


def load_split(directory, shuffle, class_names=None):
    """Load a split as 48x48 grayscale batches with one-hot labels (pixels 0..255)."""
    return tf.keras.utils.image_dataset_from_directory(
        directory,
        labels="inferred",
        label_mode="categorical",
        class_names=class_names,
        color_mode="grayscale",
        image_size=(config.IMG_SIZE, config.IMG_SIZE),
        batch_size=config.BATCH_SIZE,
        shuffle=shuffle,
        seed=config.SEED,
    )


def build_augmenter():
    """Random augmentation, applied to training images only."""
    return tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip("horizontal"),
            tf.keras.layers.RandomRotation(0.08),
            tf.keras.layers.RandomTranslation(0.1, 0.1),
            tf.keras.layers.RandomZoom(0.15),
            tf.keras.layers.RandomContrast(0.2),
        ],
        name="augmentation",
    )


def make_train_ds(ds):
    aug = build_augmenter()
    ds = ds.map(lambda x, y: (aug(x, training=True), y), num_parallel_calls=tf.data.AUTOTUNE)
    return ds.prefetch(tf.data.AUTOTUNE)


def make_eval_ds(ds):
    return ds.prefetch(tf.data.AUTOTUNE)


def class_weights_from_directory(directory, class_names):
    """Softened inverse-frequency weights (helps rare classes like 'Disgust')."""
    counts = np.array(
        [sum(1 for _ in (directory / c).iterdir()) for c in class_names], dtype=np.float64
    )
    weights = (counts.sum() / (len(counts) * counts)) ** 0.5
    return {i: float(w) for i, w in enumerate(weights)}, counts
