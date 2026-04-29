from fastapi import FastAPI, UploadFile, File
from ultralytics import YOLO
import shutil
import os

app = FastAPI()

model = YOLO("runs/detect/yolo_voc_subset/weights/best.pt")

@app.get("/")
def root():
    return {"message": "API is running"}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    file_path = f"temp_{file.filename}"

    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    results = model.predict(source=file_path, conf=0.25)

    os.remove(file_path)

    detections = []
    for r in results:
        for box in r.boxes:
            class_names = ["person", "car", "dog"]

            detections.append({
                "class": class_names[int(box.cls)],
                "confidence": float(box.conf),
                "bbox": box.xyxy.tolist()
            })

    return {"detections": detections}