"""Shared settings for training, evaluation and the webcam app."""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
TRAIN_DIR = BASE_DIR / "train"
VAL_DIR = BASE_DIR / "val"
TEST_DIR = BASE_DIR / "test"

OUTPUT_DIR = BASE_DIR / "outputs"
MODEL_PATH = OUTPUT_DIR / "emotion_model.keras"
CLASS_NAMES_PATH = OUTPUT_DIR / "class_names.json"

IMG_SIZE = 48
BATCH_SIZE = 64
EPOCHS = 40
LEARNING_RATE = 1e-3
SEED = 42
