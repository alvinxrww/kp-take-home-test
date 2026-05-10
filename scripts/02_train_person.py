# pyrefly: ignore [missing-import]
from ultralytics import YOLO

model = YOLO("yolo26n.pt")  # yolo26-nano, pretrained on coco
results = model.train(
    data="/app/data/person_detection/data.yaml",
    epochs=50,
    imgsz=640,
    batch=32,
    name="person_detector",
    project="/app/runs",
    patience=10,
    # augmentation params
    mosaic=1.0,
    mixup=0.1,
    degrees=5,
    translate=0.1,
    scale=0.3,
    fliplr=0.5,
    device=0, # gpu inside docker
)
