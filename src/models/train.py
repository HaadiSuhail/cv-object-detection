from ultralytics import YOLO

def train():
    model = YOLO("yolov8n.pt")  # lightweight model

    model.train(
        data="configs/data.yaml",
        epochs=10,
        imgsz=640,
        batch=16,
        name="yolo_voc_subset",
        device=0  # use GPU
    )

if __name__ == "__main__":
    train()