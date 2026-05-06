import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import torch
from roboflow import Roboflow
from ultralytics import YOLO

# --- Roboflow config ---
API_KEY    = "xvaqi2zo37X9eWD4Hohv"
WORKSPACE  = "basket"
PROJECT    = "smartbasket"
VERSION    = 2

# --- Training config ---
MODEL      = "yolo11m.pt"   # pretrained YOLOv11 medium
EPOCHS     = 50
IMG_SIZE   = 640
BATCH      = 16             # reduce to 8 if you run out of VRAM
DEVICE     = 0 if torch.cuda.is_available() else "cpu"


def download_dataset():
    rf = Roboflow(api_key=API_KEY)
    project = rf.workspace(WORKSPACE).project(PROJECT)
    dataset = project.version(VERSION).download("yolov8", location="data")
    return dataset.location


def find_data_yaml(base):
    # Roboflow may nest the yaml inside a subdirectory
    direct = os.path.join(base, "data.yaml")
    if os.path.exists(direct):
        return direct
    for root, _, files in os.walk(base):
        if "data.yaml" in files:
            return os.path.join(root, "data.yaml")
    raise FileNotFoundError(f"data.yaml not found under {base}")


def train(data_dir):
    data_yaml = find_data_yaml(data_dir)
    model = YOLO(MODEL)
    model.train(
        data=data_yaml,
        epochs=EPOCHS,
        imgsz=IMG_SIZE,
        batch=BATCH,
        device=DEVICE,
        project="runs",
        name="smartbasket",
        exist_ok=True,
    )
    print("\nTraining complete. Best weights saved to: runs/detect/smartbasket/weights/best.pt")


if __name__ == "__main__":
    try:
        yaml_path = find_data_yaml("data")
        print(f"Dataset already found at: {yaml_path}, skipping download.\n")
        data_dir = os.path.dirname(yaml_path)
    except FileNotFoundError:
        print("Downloading dataset from Roboflow...")
        data_dir = download_dataset()
        print(f"Dataset saved to: {data_dir}\n")

    print("Starting YOLOv11m training...")
    train(data_dir)
