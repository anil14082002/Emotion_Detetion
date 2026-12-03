"""Step 3: real-time emotion detection from the webcam.

Usage:  python webcam_emotion.py [--camera 0]
Keys:   q or ESC = quit,  s = save screenshot
"""
import argparse
import json
import time
from collections import deque

import cv2
import numpy as np
import tensorflow as tf

import config

COLORS = {
    "Angry": (0, 0, 255), "Disgust": (0, 128, 0), "Fear": (128, 0, 128),
    "Happy": (0, 215, 255), "Neutral": (200, 200, 200), "Sad": (255, 100, 0),
    "Surprise": (0, 165, 255),
}
SMOOTHING_FRAMES = 6  # average predictions over a few frames to stop flicker


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--camera", type=int, default=0)
    args = parser.parse_args()

    class_names = json.loads(config.CLASS_NAMES_PATH.read_text())
    model = tf.keras.models.load_model(config.MODEL_PATH)
    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

    cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)
    if not cap.isOpened():
        raise SystemExit(f"Could not open camera {args.camera}")

    history = deque(maxlen=SMOOTHING_FRAMES)
    prev_time = time.time()

    while True:
        ok, frame = cap.read()
        if not ok:
            continue
        frame = cv2.flip(frame, 1)  # mirror view
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(
            gray, scaleFactor=1.2, minNeighbors=5, minSize=(60, 60))

        if len(faces) == 0:
            history.clear()

        # Largest face first; only the largest gets smoothing + probability bars
        faces = sorted(faces, key=lambda f: f[2] * f[3], reverse=True)
        for i_face, (x, y, w, h) in enumerate(faces):
            roi = cv2.resize(gray[y:y + h, x:x + w], (config.IMG_SIZE, config.IMG_SIZE))
            batch = roi.astype("float32").reshape(1, config.IMG_SIZE, config.IMG_SIZE, 1)
            probs = model.predict(batch, verbose=0)[0]  # model rescales to 0..1 itself

            if i_face == 0:
                history.append(probs)
                probs = np.mean(history, axis=0)

            idx = int(np.argmax(probs))
            label = class_names[idx]
            color = COLORS.get(label, (255, 255, 255))
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            cv2.putText(frame, f"{label} {probs[idx] * 100:.0f}%", (x, max(y - 10, 20)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)

            if i_face == 0:  # probability bars
                for i, (name, p) in enumerate(zip(class_names, probs)):
                    top = 10 + i * 22
                    cv2.rectangle(frame, (100, top), (100 + int(p * 150), top + 16),
                                  COLORS.get(name, (255, 255, 255)), -1)
                    cv2.putText(frame, name, (5, top + 13), cv2.FONT_HERSHEY_SIMPLEX,
                                0.45, (255, 255, 255), 1)

        now = time.time()
        fps = 1.0 / max(now - prev_time, 1e-6)
        prev_time = now
        cv2.putText(frame, f"FPS: {fps:.0f}", (frame.shape[1] - 110, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        cv2.imshow("Facial Emotion Detection  (q = quit, s = screenshot)", frame)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        if key == ord("s"):
            path = config.OUTPUT_DIR / f"screenshot_{int(time.time())}.png"
            cv2.imwrite(str(path), frame)
            print("Saved", path)

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
