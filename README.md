# Webcam Facial Emotion Detection (FER-2013 + CNN)

Dataset layout (already in this folder): `train/ val/ test/`, each with
`Angry, Disgust, Fear, Happy, Neutral, Sad, Surprise` subfolders of 48x48 grayscale images.

## Steps

1. **Install** (Python 3.12/3.13): `pip install -r requirements.txt`
2. **Train**: `python train.py` (optionally `--epochs 20`)
   - Saves the best model to `outputs/emotion_model.keras`, class order to `outputs/class_names.json`,
     and `outputs/training_curves.png` + `outputs/training_log.csv`.
   - CPU only on native Windows: ~3 min/epoch, 40 epochs max (early stopping may stop sooner).
3. **Evaluate**: `python evaluate.py` -> test accuracy, `classification_report.txt`, `confusion_matrix.png`.
4. **Run webcam**: `python webcam_emotion.py` (`q`/ESC quits, `s` saves a screenshot, `--camera 1` for another camera).

## Files

| File | Purpose |
|---|---|
| `config.py` | Paths and hyper-parameters |
| `data.py` | Loads image folders, augmentation, class weights |
| `model.py` | CNN (Conv+BatchNorm blocks, GlobalAvgPool, Dropout) |
| `train.py` / `evaluate.py` | Training / testing |
| `webcam_emotion.py` | Haar-cascade face detection + live emotion prediction |

## Notes
- Pixels are scaled to 0..1 *inside* the model, so training and webcam preprocessing can't drift apart.
- Class weights compensate for the tiny `Disgust` class; label smoothing and augmentation reduce overfitting.
- Expect roughly 60-68% test accuracy; FER-2013 labels are noisy (human accuracy is ~65%).
- Good webcam results need a front-facing, well-lit face.
