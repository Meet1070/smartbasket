# 🛒 SmartBasket — AI Object Detection

A real-time object detection system for grocery/retail items built with **YOLOv11m** and trained on a custom Roboflow dataset.

## 🚀 Features
- Detects 22 grocery items in real-time via webcam
- Static image inference with confidence scores
- Trained on 3,295 custom-labeled images
- **mAP50: 85.5%** | **mAP50-95: 77.7%**

## 📦 Detected Classes
Apple, Banana, Biscuit, Broccoli, Capsicum, Carrot, Chocolate, Cucumber, Detergent, Juice, Ketchup, Maggie Packet, Onion, Potato, Tea, Tomato, Toothpaste, Chips, Milk, Shampoo, Soap, Softdrink

## 🧰 Tech Stack
- [YOLOv11m](https://github.com/ultralytics/ultralytics) — Object detection model
- [Roboflow](https://roboflow.com) — Dataset labeling & management
- [PyTorch](https://pytorch.org) — Deep learning framework (CUDA)
- OpenCV — Image/video processing

## ⚙️ Setup

### 1. Clone the repo
```bash
git clone https://github.com/Meet1070/smartbasket.git
cd smartbasket
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Install PyTorch with CUDA (NVIDIA GPU)
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

### 4. Download dataset from Roboflow
Update `API_KEY`, `WORKSPACE`, `PROJECT`, `VERSION` in `train.py`, then:
```bash
python train.py
```

## 🏋️ Training
```bash
python train.py
```
- Model: YOLOv11m pretrained on COCO
- Epochs: 50 | Image size: 640 | Batch: 16
- Hardware: NVIDIA RTX 4060 Laptop GPU

## 🖼️ Static Image Prediction
```bash
python predict.py path\to\image.jpg
```
Output image saved as `output_<filename>.jpg`

## ✅ Validate Dataset Quality
```bash
python validate.py
```
Prints mAP, Precision, Recall and shows sample predictions.

## 📷 Real-Time Webcam Detection
```bash
python realtime.py
```
Press `q` to quit.

## 📊 Model Performance (v1)

| Class | mAP50 |
|---|---|
| Biscuit | 0.995 |
| Detergent | 0.995 |
| Potato | 0.995 |
| Chips | 0.995 |
| Ketchup | 0.995 |
| Tea | 0.982 |
| Onion | 0.945 |
| Milk | 0.926 |
| Capsicum | 0.926 |
| Juice | 0.893 |
| Softdrink | 0.897 |
| Tomato | 0.912 |
| Cucumber | 0.801 |
| Broccoli | 0.774 |
| Maggie Packet | 0.745 |
| Banana | 0.742 |
| Carrot | 0.712 |
| Apple | 0.546 |
| Toothpaste | 0.205 ⚠️ |
| **Overall** | **0.855** |

## 🗺️ Roadmap
- [ ] Improve Toothpaste & Apple detection (add more training data)
- [ ] Add price lookup per detected item
- [ ] Build a web UI (Flask/FastAPI)
- [ ] Deploy to mobile (ONNX export)

## 📁 Project Structure
```
smartbasket/
├── train.py        # Download dataset + train YOLOv11m
├── validate.py     # Metrics + sample prediction viewer
├── predict.py      # Static image inference
├── realtime.py     # Live webcam detection
├── requirements.txt
└── README.md
```
