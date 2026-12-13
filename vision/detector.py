import os
import time
import cv2
from pydantic import BaseModel
from ultralytics import YOLO

class DetectedBox(BaseModel):
    box_id: int
    row_index: int          # 1 = Top row, 2 = Middle/Eye-Level, etc.
    shelf_zone: str         # TOP_SHELF | EYE_LEVEL | BOTTOM_SHELF
    bbox: list[int]         # [x1, y1, x2, y2] in pixels
    width_px: int
    height_px: int
    confidence: float

class DetectionResult(BaseModel):
    image_path: str
    annotated_image_path: str
    image_width: int
    image_height: int
    total_facings_detected: int
    total_rows: int
    latency_ms: float
    boxes: list[DetectedBox]

# COCO classes relevant to retail beverage containers (39: bottle, 41: cup/can)
RETAIL_CONTAINER_CLASSES = [39, 41]

def assign_shelf_rows(raw_boxes: list[dict], img_height: int) -> tuple[list[dict], int]:
    """
    Clusters detected boxes into horizontal shelf/cooler rows based on vertical center,
    then sorts left-to-right within each row so IDs [1], [2], [3] read naturally.
    """
    if not raw_boxes:
        return [], 0

    # Sort top-to-bottom by vertical center
    raw_boxes.sort(key=lambda b: b["y_center"])
    row_threshold = img_height * 0.12  # 12% of image height separates shelf rows

    rows: list[list[dict]] = [[raw_boxes[0]]]
    for box in raw_boxes[1:]:
        prev_row_avg_y = sum(b["y_center"] for b in rows[-1]) / len(rows[-1])
        if abs(box["y_center"] - prev_row_avg_y) <= row_threshold:
            rows[-1].append(box)
        else:
            rows.append([box])

    total_rows = len(rows)
    ordered = []
    for r_idx, row in enumerate(rows, start=1):
        # Sort left-to-right within the row
        row.sort(key=lambda b: b["bbox"][0])

        # Map row index to retail merchandising zone
        if total_rows == 1:
            zone = "EYE_LEVEL"
        elif r_idx == 1:
            zone = "TOP_SHELF"
        elif r_idx == total_rows:
            zone = "BOTTOM_SHELF"
        else:
            zone = "EYE_LEVEL"

        for b in row:
            b["row_index"] = r_idx
            b["shelf_zone"] = zone
            ordered.append(b)

    return ordered, total_rows

def detect_facings(
    image_path: str,
    output_path: str = "output/annotated_stage1.jpg",
    conf_threshold: float = 0.20,
    iou_threshold: float = 0.50,
) -> DetectionResult:
    start = time.perf_counter()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Could not read image at {image_path}")
    img_h, img_w = img.shape[:2]

    # Load lightweight YOLOv8 Nano (auto-downloads ~6MB weights on first run)
    model = YOLO("yolov8n.pt")
    results = model.predict(
        source=image_path,
        classes=RETAIL_CONTAINER_CLASSES,
        conf=conf_threshold,
        iou=iou_threshold,
        verbose=False,
    )

    raw_boxes = []
    for box in results[0].boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        raw_boxes.append({
            "bbox": [x1, y1, x2, y2],
            "width_px": x2 - x1,
            "height_px": y2 - y1,
            "y_center": (y1 + y2) / 2.0,
            "confidence": round(float(box.conf[0]), 3),
        })

    ordered_boxes, total_rows = assign_shelf_rows(raw_boxes, img_h)

    # Draw Set-of-Mark (SoM) numbered bounding boxes for Stage 2 VLM grounding
    annotated = img.copy()
    detected_models: list[DetectedBox] = []

    for idx, b in enumerate(ordered_boxes, start=1):
        x1, y1, x2, y2 = b["bbox"]
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)

        label = f"[{idx}]"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(annotated, (x1, max(0, y1 - th - 6)), (x1 + tw + 4, y1), (0, 255, 0), -1)
        cv2.putText(
            annotated, label, (x1 + 2, max(th, y1 - 4)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2
        )

        detected_models.append(DetectedBox(
            box_id=idx,
            row_index=b["row_index"],
            shelf_zone=b["shelf_zone"],
            bbox=b["bbox"],
            width_px=b["width_px"],
            height_px=b["height_px"],
            confidence=b["confidence"],
        ))

    cv2.imwrite(output_path, annotated)
    latency_ms = round((time.perf_counter() - start) * 1000, 2)

    return DetectionResult(
        image_path=image_path,
        annotated_image_path=output_path,
        image_width=img_w,
        image_height=img_h,
        total_facings_detected=len(detected_models),
        total_rows=total_rows,
        latency_ms=latency_ms,
        boxes=detected_models,
    )

if __name__ == "__main__":
    sample = "data/sample_shelves/beer_cooler.jpg"
    if not os.path.exists(sample):
        print(f"Please save a real beer shelf/cooler photo at: {sample}")
    else:
        res = detect_facings(sample)
        print(f"Detected {res.total_facings_detected} facings across {res.total_rows} rows in {res.latency_ms}ms")
        print(f"Annotated image saved to: {res.annotated_image_path}")
        for b in res.boxes[:5]:
            print(f"  Box [{b.box_id}] | Row {b.row_index} ({b.shelf_zone}) | width={b.width_px}px | conf={b.confidence}")