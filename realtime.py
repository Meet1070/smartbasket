"""
Real-time webcam object detection using the trained YOLOv11m model.
Press 'q' to quit.
"""
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
from ultralytics import YOLO
import cv2

WEIGHTS    = "runs/detect/runs/smartbasket/weights/best.pt"
CAMERA_ID  = 0      # 0 = default webcam; change to 1, 2... for external cameras
CONF       = 0.5    # confidence threshold
IMG_SIZE   = 640


def run():
    model = YOLO(WEIGHTS)

    cap = cv2.VideoCapture(CAMERA_ID)
    if not cap.isOpened():
        print(f"Cannot open camera {CAMERA_ID}")
        return

    print("Real-time detection started. Press 'q' to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame.")
            break

        results = model.predict(frame, conf=CONF, imgsz=IMG_SIZE, device=0 if __import__("torch").cuda.is_available() else "cpu", verbose=False)
        annotated = results[0].plot()

        fps = results[0].speed.get("inference", 0)
        cv2.putText(annotated, f"Inference: {fps:.1f}ms", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        cv2.imshow("SmartBasket — Real-Time Detection", annotated)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    import os
    if not os.path.exists(WEIGHTS):
        print(f"Weights not found at {WEIGHTS}. Run train.py first.")
    else:
        run()
