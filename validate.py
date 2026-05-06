"""
Run this after training to check dataset/model quality on static images.
Shows predictions vs ground truth and prints mAP, precision, recall.
"""
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import glob
import random
import cv2
from ultralytics import YOLO

import glob as _glob

WEIGHTS    = "runs/detect/runs/smartbasket/weights/best.pt"
VALID_DIR  = "data/valid/images"

def _find_data_yaml():
    matches = _glob.glob("data/**/data.yaml", recursive=True)
    if not matches:
        raise FileNotFoundError("data.yaml not found under data/")
    return matches[0]

DATA_YAML  = _find_data_yaml()
CONF       = 0.25           # confidence threshold for display
NUM_SAMPLES = 8             # how many random validation images to visualise


def run_metrics():
    model = YOLO(WEIGHTS)
    print("Running validation metrics on validation split...")
    metrics = model.val(data=DATA_YAML, device=0 if __import__("torch").cuda.is_available() else "cpu")
    print(f"\nmAP50      : {metrics.box.map50:.4f}")
    print(f"mAP50-95   : {metrics.box.map:.4f}")
    print(f"Precision  : {metrics.box.mp:.4f}")
    print(f"Recall     : {metrics.box.mr:.4f}")


def visualise_samples():
    model = YOLO(WEIGHTS)
    images = glob.glob(os.path.join(VALID_DIR, "*.jpg")) + \
             glob.glob(os.path.join(VALID_DIR, "*.png"))

    if not images:
        print(f"No images found in {VALID_DIR}")
        return

    samples = random.sample(images, min(NUM_SAMPLES, len(images)))
    print(f"\nShowing {len(samples)} sample predictions. Press any key to advance, 'q' to quit.")

    for img_path in samples:
        results = model.predict(img_path, conf=CONF, device=0 if __import__("torch").cuda.is_available() else "cpu", verbose=False)
        annotated = results[0].plot()
        cv2.imshow(f"Prediction: {os.path.basename(img_path)}", annotated)
        key = cv2.waitKey(0)
        cv2.destroyAllWindows()
        if key == ord("q"):
            break


if __name__ == "__main__":
    if not os.path.exists(WEIGHTS):
        print(f"Weights not found at {WEIGHTS}. Run train.py first.")
    else:
        run_metrics()
        visualise_samples()
