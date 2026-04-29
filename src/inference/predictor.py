from ultralytics import YOLO

def run_inference():
    model = YOLO("runs/detect/yolo_voc_subset/weights/best.pt")

    results = model.predict(
        source="data/processed/images/val",
        save=True,
        conf=0.25,
        name="trained_model_preds"
    )

if __name__ == "__main__":
    run_inference()