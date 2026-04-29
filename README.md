# CV Object Detection Pipeline (YOLOv8)

This project implements an end-to-end object detection pipeline using the Pascal VOC dataset.

It includes:
- Data preprocessing (VOC → YOLO format)
- Model training (baseline + fine-tuned)
- Evaluation & error analysis
- FastAPI-based inference API

---

## 📂 Dataset

Download Pascal VOC 2012 dataset from:

https://www.kaggle.com/datasets/gopalbhattrai/pascal-voc-2012-dataset

Place it in:

data/raw/

Example:
data/raw/VOC2012_train_val/
data/raw/VOC2012_test/

---

## ⚙️ Setup

```bash
pip install -r requirements.txt

🛠️ Data Preparation

python src/data/build_dataset.py

🧠 Train Model

python src/models/train.py

🔍 Run Inference (Script)

python src/inference/predictor.py

🚀 Run FastAPI

python -m uvicorn src.inference.api:app --reload

Open:
http://127.0.0.1:8000/docs

📸 Make Prediction
Go to /docs
Click /predict
Upload an image
Click Execute

You will get:

class name
confidence
bounding box

📊 Models
Baseline: YOLOv8n (pretrained)
Fine-tuned: YOLOv8n (trained on VOC subset)
📄 Report

See REPORT.md for detailed explanation of:

Data processing
Model selection
Evaluation
Error analysis
Deployment decisions

```

---

# 📦 requirements.txt

text
ultralytics
fastapi
uvicorn
torch
torchvision
opencv-python
pillow
tqdm
pyyaml