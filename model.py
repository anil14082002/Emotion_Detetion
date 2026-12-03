"""CNN architecture. Rescaling is part of the model, so callers pass raw 0..255 pixels."""
import tensorflow as tf
from tensorflow.keras import layers, regularizers

import config


def conv_block(x, filters, n_convs, dropout):
    for _ in range(n_convs):
        x = layers.Conv2D(
            filters, 3, padding="same", use_bias=False,
            kernel_regularizer=regularizers.l2(1e-4),
        )(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D(2)(x)
    return layers.Dropout(dropout)(x)


def build_model(num_classes):
    inputs = layers.Input(shape=(config.IMG_SIZE, config.IMG_SIZE, 1))
    x = layers.Rescaling(1.0 / 255)(inputs)  # same preprocessing in training + webcam

    # Fewer convs in the big early (48x48 / 24x24) layers keeps CPU training fast.
    x = conv_block(x, 32, 1, 0.20)    # 48 -> 24
    x = conv_block(x, 64, 1, 0.25)    # 24 -> 12
    x = conv_block(x, 128, 2, 0.30)   # 12 -> 6
    x = conv_block(x, 256, 2, 0.35)   # 6  -> 3

    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(256, use_bias=False, kernel_regularizer=regularizers.l2(1e-4))(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = tf.keras.Model(inputs, outputs, name="fer_cnn")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(config.LEARNING_RATE),
        loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.05),
        metrics=["accuracy"],
    )
    return model
