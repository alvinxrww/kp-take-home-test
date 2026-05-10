# pyrefly: ignore [missing-import]
from ultralytics import YOLO

model = YOLO("yolo26n.pt")  # yolo26-nano
results = model.train(
    data="/app/data/ppe_detection/data.yaml",
    epochs=80,
    imgsz=320,  # cropped images are smaller
    batch=128,
    name="ppe_detector",
    project="/app/runs",
    patience=15,
    # augmentation params
    mosaic=1.0,
    mixup=0.1,
    degrees=10,
    translate=0.15,
    scale=0.4,
    fliplr=0.5,
    hsv_h=0.015,
    hsv_s=0.5,  # strong saturation jitter for PPE color variability
    hsv_v=0.3,
    device=0,
)
