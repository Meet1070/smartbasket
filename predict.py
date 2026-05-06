import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import cv2
from ultralytics import YOLO

WEIGHTS = "runs/detect/runs/smartbasket/weights/best.pt"
CONF    = 0.25  # confidence threshold (lower = detect more, higher = stricter)


def predict(image_path):
    model = YOLO(WEIGHTS)
    results = model.predict(image_path, conf=CONF, device=0, verbose=False)

    annotated = results[0].plot()

    # Print detected objects
    boxes = results[0].boxes
    names = results[0].names
    print(f"\nDetected {len(boxes)} object(s):")
    for box in boxes:
        cls  = int(box.cls)
        conf = float(box.conf)
        print(f"  - {names[cls]}: {conf:.2%} confidence")

    # Save output
    out_path = "output_" + os.path.basename(image_path)
    cv2.imwrite(out_path, annotated)
    print(f"Saved to: {out_path}")

    # Open with default Windows image viewer
    os.startfile(os.path.abspath(out_path))


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python predict.py <image_path>")
        print("Example: python predict.py test.jpg")
    else:
        predict(sys.argv[1])
