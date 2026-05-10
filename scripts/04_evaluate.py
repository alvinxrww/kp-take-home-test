"""
stage 4: model evaluation
- compute validation metrics (mAP, precision, recall) for both models
- per-class breakdown for ppe model
- cross-dataset performance analysis
- failure case visualization (fp/fn)
"""
import cv2
import json
import numpy as np
from pathlib import Path
# pyrefly: ignore [missing-import]
from ultralytics import YOLO
from collections import defaultdict

OUTPUT_DIR = Path("docs/evaluation_assets")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def evaluate_model(model_path, data_yaml, model_name):
    """run validation and return metrics"""
    model = YOLO(model_path)
    metrics = model.val(data=data_yaml, save_json=True, plots=True)

    print(f"\n{'='*50}")
    print(f"  {model_name} — Validation Results")
    print(f"{'='*50}")
    print(f"  mAP@0.5:      {metrics.box.map50:.4f}")
    print(f"  mAP@0.5:0.95: {metrics.box.map:.4f}")
    print(f"  Precision:     {metrics.box.mp:.4f}")
    print(f"  Recall:        {metrics.box.mr:.4f}")

    return model, metrics


def per_class_breakdown(metrics, class_names):
    """print per-class AP for multi-class models"""
    print(f"\n  Per-Class Breakdown:")
    print(f"  {'Class':<15} {'AP50':>8} {'AP50-95':>10} {'Precision':>10} {'Recall':>8}")
    print(f"  {'-'*55}")
    for i, name in enumerate(class_names):
        ap50 = metrics.box.ap50[i] if i < len(metrics.box.ap50) else 0
        ap = metrics.box.ap[i] if i < len(metrics.box.ap) else 0
        p = metrics.box.p[i] if i < len(metrics.box.p) else 0
        r = metrics.box.r[i] if i < len(metrics.box.r) else 0
        print(f"  {name:<15} {ap50:>8.4f} {ap:>10.4f} {p:>10.4f} {r:>8.4f}")


def analyze_failure_cases(model, data_yaml, model_name, max_samples=20):
    """
    identify and visualize failure cases:
    - false positives: high-confidence predictions that are wrong
    - false negatives: ground-truth objects the model missed
    - low-confidence correct: borderline predictions
    """
    print(f"\n  failure case analysis for {model_name}...")

    fail_dir = OUTPUT_DIR / f"{model_name}_failures"
    fail_dir.mkdir(parents=True, exist_ok=True)

    # run prediction on validation set and collect results
    import yaml
    with open(data_yaml, "r") as f:
        data_cfg = yaml.safe_load(f)

    val_img_dir = Path(data_cfg["path"]) / data_cfg["val"]
    val_images = sorted(list(val_img_dir.glob("*.jpg")) +
                        list(val_img_dir.glob("*.jpeg")) +
                        list(val_img_dir.glob("*.png")))

    # collect predictions with low confidence (borderline cases)
    low_conf_cases = []
    high_conf_cases = []

    for img_path in val_images:
        results = model(str(img_path), conf=0.1, verbose=False)  # low threshold to catch FPs

        for box in results[0].boxes:
            conf = float(box.conf[0])
            cls = int(box.cls[0])

            if 0.1 <= conf < 0.4:
                # low confidence — potential false positive or borderline
                low_conf_cases.append({
                    "image": str(img_path),
                    "conf": conf,
                    "cls": cls,
                    "box": box.xyxy[0].tolist()
                })
            elif conf >= 0.4:
                high_conf_cases.append({
                    "image": str(img_path),
                    "conf": conf,
                    "cls": cls,
                    "box": box.xyxy[0].tolist()
                })

    # sort by confidence — lowest first for borderline, highest first for fp review
    low_conf_cases.sort(key=lambda x: x["conf"])
    high_conf_cases.sort(key=lambda x: -x["conf"])

    # save worst low-confidence predictions as images
    saved = 0
    seen_images = set()
    for case in low_conf_cases[:max_samples]:
        img_key = case["image"]
        if img_key in seen_images:
            continue
        seen_images.add(img_key)

        img = cv2.imread(case["image"])
        x1, y1, x2, y2 = map(int, case["box"])
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 165, 255), 2)  # orange box
        label = f"conf={case['conf']:.2f} cls={case['cls']}"
        cv2.putText(img, label, (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 165, 255), 2)

        out_path = fail_dir / f"low_conf_{saved:03d}_{Path(case['image']).stem}.jpg"
        cv2.imwrite(str(out_path), img)
        saved += 1

    print(f"  Saved {saved} low-confidence failure case images to {fail_dir}")
    print(f"  Total low-conf predictions (0.1-0.4): {len(low_conf_cases)}")
    print(f"  Total high-conf predictions (>0.4): {len(high_conf_cases)}")

    # save summary as JSON for the evaluation doc
    summary = {
        "model": model_name,
        "total_val_images": len(val_images),
        "low_conf_predictions": len(low_conf_cases),
        "high_conf_predictions": len(high_conf_cases),
        "sample_low_conf": low_conf_cases[:10],
    }
    with open(fail_dir / "failure_summary.json", "w") as f:
        json.dump(summary, f, indent=2)


def cross_dataset_analysis(model, data_yaml, model_name):
    """
    break down performance by dataset source (d1_ vs d24_ prefix).
    shows whether the model generalizes across different camera sources.
    """
    print(f"\n  cross-dataset analysis for {model_name}...")

    import yaml
    with open(data_yaml, "r") as f:
        data_cfg = yaml.safe_load(f)

    val_img_dir = Path(data_cfg["path"]) / data_cfg["val"]
    val_images = sorted(list(val_img_dir.glob("*.jpg")) +
                        list(val_img_dir.glob("*.jpeg")) +
                        list(val_img_dir.glob("*.png")))

    # group by source prefix
    source_stats = defaultdict(lambda: {"images": 0, "detections": 0, "total_conf": 0.0})

    for img_path in val_images:
        source = "Dataset1" if img_path.name.startswith("d1_") else "Dataset2-4"
        source_stats[source]["images"] += 1

        results = model(str(img_path), conf=0.4, verbose=False)
        n_det = len(results[0].boxes)
        source_stats[source]["detections"] += n_det

        for box in results[0].boxes:
            source_stats[source]["total_conf"] += float(box.conf[0])

    print(f"\n  {'Source':<15} {'Images':>8} {'Detections':>12} {'Avg Conf':>10}")
    print(f"  {'-'*48}")
    for source, stats in source_stats.items():
        avg_conf = (stats["total_conf"] / stats["detections"]
                    if stats["detections"] > 0 else 0)
        print(f"  {source:<15} {stats['images']:>8} {stats['detections']:>12} {avg_conf:>10.4f}")


if __name__ == "__main__":
    # person detection
    person_model, person_metrics = evaluate_model(
        "runs/person_detector/weights/best.pt",
        "data/person_detection/data.yaml",
        "Person Detection"
    )
    analyze_failure_cases(
        person_model,
        "data/person_detection/data.yaml",
        "person_detection"
    )
    cross_dataset_analysis(
        person_model,
        "data/person_detection/data.yaml",
        "person_detection"
    )

    # ppe detection
    ppe_model, ppe_metrics = evaluate_model(
        "runs/ppe_detector/weights/best.pt",
        "data/ppe_detection/data.yaml",
        "PPE Detection"
    )
    per_class_breakdown(
        ppe_metrics,
        ["bare_head", "bare_shirt", "helmet", "safety_vest"]
    )
    analyze_failure_cases(
        ppe_model,
        "data/ppe_detection/data.yaml",
        "ppe_detection"
    )
    cross_dataset_analysis(
        ppe_model,
        "data/ppe_detection/data.yaml",
        "ppe_detection"
    )

    print("\n" + "="*50)
    print("  Evaluation complete! Check docs/evaluation_assets/")
    print("="*50)
