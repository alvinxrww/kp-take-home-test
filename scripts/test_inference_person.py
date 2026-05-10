# pyrefly: ignore [missing-import]
from ultralytics import YOLO
import os
import glob

def main():
    model_path = "/app/runs/person_detector/weights/best.pt"
    
    if not os.path.exists(model_path):
        print(f"Error: Model not found at {model_path}")
        print("Did the training script finish successfully?")
        return

    print("loading model...")
    model = YOLO(model_path)

    val_images_dir = "/app/data/person_detection/images/val"
    
    # sample 5 .jpg files
    image_paths = glob.glob(os.path.join(val_images_dir, "*.jpg"))[:5]

    if not image_paths:
        print(f"⚠️ No validation images found in {val_images_dir} to test on.")
        return

    print(f"🔍 Running inference on {len(image_paths)} images...")

    # run inference
    results = model.predict(
        source=image_paths,
        save=True,
        project="/app/output",
        name="person_inference",
        conf=0.25,
        device=0
    )

    print("\nInference complete!")
    print("Go check the `output/person_inference` folder on your host machine to see the drawn bounding boxes!")

if __name__ == "__main__":
    main()
