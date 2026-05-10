"""
stage 5: generalization test
- two-stage inference pipeline: person detection → crop → ppe detection
- process all 3 evaluation videos
- output annotated videos with compliance visualization
- save key frame screenshots for documentation
"""
import cv2
import os
from pathlib import Path
# pyrefly: ignore [missing-import]
from ultralytics import YOLO

person_model = YOLO("runs/person_detector/weights/best.pt")
ppe_model = YOLO("runs/ppe_detector/weights/best.pt")

PPE_NAMES = ['bare_head', 'bare_shirt', 'helmet', 'safety_vest']
SCREENSHOT_DIR = Path("docs/evaluation_assets/generalization_screenshots")
SCREENSHOT_DIR.mkdir(parents=True, exist_ok=True)


def process_video(video_path, output_path, screenshot_interval=150):
    """
    two-stage inference pipeline:
    1. detect persons in full frame
    2. crop each person region
    3. run ppe detection on each crop
    4. annotate frame with compliance status

    args:
        video_path: path to input video
        output_path: path to save annotated output video
        screenshot_interval: save a screenshot every N frames
    """
    cap = cv2.VideoCapture(str(video_path))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    writer = cv2.VideoWriter(str(output_path),
                              cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))

    video_name = Path(video_path).stem
    frame_count = 0
    total_persons = 0
    total_violations = 0
    screenshots_saved = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # stage 1: detect persons in full frame
        person_results = person_model(frame, conf=0.5, verbose=False)

        frame_persons = 0
        frame_violations = 0

        for box in person_results[0].boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            person_conf = float(box.conf[0])

            # crop person region with padding
            pad = 10
            cx1, cy1 = max(0, x1 - pad), max(0, y1 - pad)
            cx2, cy2 = min(w, x2 + pad), min(h, y2 + pad)
            crop = frame[cy1:cy2, cx1:cx2]

            # skip invalid crops
            if crop.shape[0] < 10 or crop.shape[1] < 10:
                continue

            # stage 2: detect ppe on cropped person
            ppe_results = ppe_model(crop, conf=0.4, verbose=False)

            # determine compliance
            has_helmet, has_vest = False, False
            ppe_details = []

            for pbox in ppe_results[0].boxes:
                cls = int(pbox.cls[0])
                name = PPE_NAMES[cls]
                pconf = float(pbox.conf[0])
                ppe_details.append(f"{name}({pconf:.2f})")
                if name == 'helmet':
                    has_helmet = True
                if name == 'safety_vest':
                    has_vest = True

            # draw person bounding box
            is_compliant = has_helmet and has_vest
            color = (0, 255, 0) if is_compliant else (0, 0, 255)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

            # violation label
            label_parts = []
            if not has_helmet:
                label_parts.append("NO HELMET")
            if not has_vest:
                label_parts.append("NO VEST")
            label = " | ".join(label_parts) if label_parts else "COMPLIANT"
            cv2.putText(frame, label, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

            # confidence annotation
            conf_label = f"p={person_conf:.2f}"
            cv2.putText(frame, conf_label, (x1, y2 + 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

            frame_persons += 1
            if not is_compliant:
                frame_violations += 1

        total_persons += frame_persons
        total_violations += frame_violations

        # frame counter overlay
        info = f"Frame {frame_count}/{total_frames} | Persons: {frame_persons} | Violations: {frame_violations}"
        cv2.putText(frame, info, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        writer.write(frame)

        # save periodic screenshots for documentation
        if frame_count % screenshot_interval == 0 and frame_persons > 0:
            ss_path = SCREENSHOT_DIR / f"{video_name}_frame{frame_count:05d}.jpg"
            cv2.imwrite(str(ss_path), frame)
            screenshots_saved += 1

        frame_count += 1
        if frame_count % 100 == 0:
            print(f"  [{video_name}] Processed {frame_count}/{total_frames} frames")

    cap.release()
    writer.release()

    print(f"\n  [{video_name}] Complete:")
    print(f"    Frames: {frame_count}")
    print(f"    Total persons detected: {total_persons}")
    print(f"    Total violations flagged: {total_violations}")
    print(f"    Screenshots saved: {screenshots_saved}")

    return {
        "video": video_name,
        "frames": frame_count,
        "total_persons": total_persons,
        "total_violations": total_violations,
        "screenshots": screenshots_saved,
    }


if __name__ == "__main__":
    video_dir = Path("resources/Test Footages")
    output_dir = Path("output")
    output_dir.mkdir(exist_ok=True)

    all_stats = []

    for vid in sorted(video_dir.glob("*.mp4")):
        out = output_dir / f"result_{vid.name}"
        print(f"\nProcessing {vid.name}...")
        stats = process_video(vid, out)
        all_stats.append(stats)

    print("\n" + "=" * 60)
    print("  Generalization Test Summary")
    print("=" * 60)
    print(f"  {'Video':<20} {'Frames':>8} {'Persons':>10} {'Violations':>12}")
    print(f"  {'-'*52}")
    for s in all_stats:
        print(f"  {s['video']:<20} {s['frames']:>8} {s['total_persons']:>10} {s['total_violations']:>12}")
    print(f"\n  Screenshots saved to: {SCREENSHOT_DIR}")
    print(f"  Output videos saved to: {output_dir}")
