from ultralytics import YOLO

def run_inference():
    model = YOLO("yolov8n.pt")

    results = model.predict(
        source="data/processed/images/val",
        save=True,
        conf=0.25,
        name="baseline_preds"
    )

if __name__ == "__main__":
    run_inference()