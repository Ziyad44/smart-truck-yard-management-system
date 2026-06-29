import cv2
import re
import time
import argparse
from collections import defaultdict, Counter
from pathlib import Path

import easyocr
from ultralytics import YOLO

from paths import DEFAULT_MODEL, DEFAULT_TEST_IMAGES, DEFAULT_TEST_LABELS


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def preprocess_for_ocr(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    h, w = gray.shape[:2]
    if w < 260:
        scale = 260 / max(w, 1)
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

    gray = cv2.bilateralFilter(gray, 7, 50, 50)
    return gray


def make_ocr_variants(img):
    gray = preprocess_for_ocr(img)

    th1 = cv2.adaptiveThreshold(
        gray, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31, 12
    )

    th2 = cv2.adaptiveThreshold(
        gray, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        31, 12
    )

    return [gray, th1, th2]


def split_ksa_plate_regions(plate_img):
    """
    Saudi plate layout:
    - right strip usually has KSA mark/logo
    - upper row is Arabic
    - lower row is English letters + digits

    We keep the lower main area for English OCR.
    """
    h, w = plate_img.shape[:2]

    # remove right-side vertical strip
    main = plate_img[:, :int(w * 0.82)]

    # keep mostly lower row
    bottom = main[int(h * 0.50):int(h * 0.93), :]

    bw = bottom.shape[1]

    # left side is digits, right side is letters in the English row
    numbers_roi = bottom[:, :int(bw * 0.52)]
    letters_roi = bottom[:, int(bw * 0.52):]

    return bottom, numbers_roi, letters_roi


def clean_letters(text):
    text = text.upper()

    # common OCR confusions in letter area
    text = text.replace("0", "O")
    text = text.replace("1", "I")
    text = text.replace("5", "S")
    text = text.replace("8", "B")
    text = text.replace("6", "G")
    text = text.replace("7", "T")

    text = re.sub(r"[^A-Z]", "", text)
    return text[:3]


def clean_digits(text):
    text = text.upper()

    # common OCR confusions in digit area
    text = text.replace("O", "0")
    text = text.replace("D", "0")
    text = text.replace("Q", "0")
    text = text.replace("I", "1")
    text = text.replace("L", "1")
    text = text.replace("Z", "2")
    text = text.replace("S", "5")
    text = text.replace("B", "8")
    text = text.replace("T", "7")

    text = re.sub(r"[^0-9]", "", text)
    return text[:4]


def is_valid_plate_format(letters, digits):
    # Saudi rule requested: exactly 3 letters, 1 to 4 digits
    return len(letters) == 3 and 1 <= len(digits) <= 4


def read_best_text(reader, images, allowlist=None):
    """
    Try OCR on multiple image variants and return best candidate text.
    """
    candidates = []

    for img in images:
        try:
            results = reader.readtext(
                img,
                detail=1,
                paragraph=False,
                allowlist=allowlist
            )
        except Exception:
            continue

        for item in results:
            _, txt, conf = item
            candidates.append((txt, float(conf)))

    if not candidates:
        return ""

    candidates.sort(key=lambda x: (x[1], len(x[0])), reverse=True)
    return candidates[0][0]


def extract_from_bottom_fallback(reader, bottom_img, debug=False):
    """
    OCR whole bottom row as fallback and split letters/digits from combined output.
    """
    variants = make_ocr_variants(bottom_img)
    raw = read_best_text(reader, variants, allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789")
    raw_clean = re.sub(r"[^A-Z0-9]", "", raw.upper())

    letters_parts = re.findall(r"[A-Z]+", raw_clean)
    digits_parts = re.findall(r"\d+", raw_clean)

    letters = clean_letters("".join(letters_parts)) if letters_parts else ""
    digits = clean_digits("".join(digits_parts)) if digits_parts else ""

    if debug:
        print(f"[DEBUG] bottom_raw={raw!r} -> letters={letters!r}, digits={digits!r}")

    return letters, digits


def ocr_plate_english(reader, plate_img, debug=False):
    bottom, numbers_roi, letters_roi = split_ksa_plate_regions(plate_img)

    number_variants = make_ocr_variants(numbers_roi)
    letter_variants = make_ocr_variants(letters_roi)

    raw_numbers = read_best_text(reader, number_variants, allowlist="0123456789ODQILZSBT")
    raw_letters = read_best_text(reader, letter_variants, allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ015867")

    digits = clean_digits(raw_numbers)
    letters = clean_letters(raw_letters)

    # fallback on whole bottom row if needed
    if len(letters) != 3 or len(digits) == 0:
        fb_letters, fb_digits = extract_from_bottom_fallback(reader, bottom, debug=debug)

        if len(letters) != 3 and fb_letters:
            letters = fb_letters

        # prefer longer digit result if fallback is better
        if len(fb_digits) > len(digits):
            digits = fb_digits

    display = f"{letters} {digits}".strip() if is_valid_plate_format(letters, digits) else ""

    if debug:
        print(f"[DEBUG] letters_raw={raw_letters!r} -> {letters!r}")
        print(f"[DEBUG] digits_raw={raw_numbers!r} -> {digits!r}")
        print(f"[DEBUG] display={display!r}")

    return {
        "letters": letters,
        "digits": digits,
        "display": display
    }


def make_track_key(x1, y1, x2, y2, grid=40):
    cx = (x1 + x2) // 2
    cy = (y1 + y2) // 2
    return (cx // grid, cy // grid)


def stable_vote(items, keep=15, min_count=2):
    """
    Choose most stable value.
    Prefer higher count first, then longer string.
    """
    if not items:
        return ""

    items = items[-keep:]
    counts = Counter(items)
    best_value, best_count = sorted(counts.items(), key=lambda x: (x[1], len(x[0])), reverse=True)[0]

    return best_value if best_count >= min_count else ""


def draw_label(frame, x1, y1, x2, y2, label, conf):
    color = (0, 255, 0)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

    text = f"{label} ({conf:.2f})" if label else f"plate ({conf:.2f})"
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)

    py = max(30, y1 - 10)
    cv2.rectangle(frame, (x1, py - th - 10), (x1 + tw + 10, py + 5), color, -1)
    cv2.putText(
        frame,
        text,
        (x1 + 5, py - 5),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 0, 0),
        2,
        cv2.LINE_AA
    )


def yolo_label_to_xyxy(label_line, img_width, img_height):
    parts = label_line.strip().split()
    if len(parts) < 5:
        return None

    class_id = int(float(parts[0]))
    x_center, y_center, width, height = map(float, parts[1:5])

    box_width = width * img_width
    box_height = height * img_height
    cx = x_center * img_width
    cy = y_center * img_height

    x1 = max(0.0, cx - box_width / 2)
    y1 = max(0.0, cy - box_height / 2)
    x2 = min(float(img_width), cx + box_width / 2)
    y2 = min(float(img_height), cy + box_height / 2)

    return {
        "class_id": class_id,
        "box": (x1, y1, x2, y2)
    }


def box_iou(box_a, box_b):
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    inter_width = max(0.0, inter_x2 - inter_x1)
    inter_height = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_width * inter_height

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter_area

    return inter_area / union if union > 0 else 0.0


def load_yolo_labels(label_path, img_width, img_height):
    if not label_path.exists():
        return []

    labels = []
    for line in label_path.read_text().splitlines():
        if not line.strip():
            continue

        label = yolo_label_to_xyxy(line, img_width, img_height)
        if label is not None:
            labels.append(label)

    return labels


def evaluate_plate_model(model_path, test_images, test_labels, conf=0.25, iou_threshold=0.5):
    image_dir = Path(test_images)
    label_dir = Path(test_labels)

    if not image_dir.exists():
        print(f"Test images folder not found: {image_dir}")
        return

    if not label_dir.exists():
        print(f"Test labels folder not found: {label_dir}")
        return

    image_paths = sorted(
        path for path in image_dir.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )

    if not image_paths:
        print(f"No test images found in: {image_dir}")
        return

    detector = YOLO(model_path)

    total_gt = 0
    total_predictions = 0
    true_positives = 0
    false_positives = 0
    matched_ious = []

    for image_path in image_paths:
        image = cv2.imread(str(image_path))
        if image is None:
            print(f"Skipping unreadable image: {image_path}")
            continue

        img_height, img_width = image.shape[:2]
        label_path = label_dir / f"{image_path.stem}.txt"
        ground_truths = load_yolo_labels(label_path, img_width, img_height)
        total_gt += len(ground_truths)

        result = detector.predict(str(image_path), conf=conf, verbose=False)[0]
        predictions = []

        if result.boxes is not None:
            boxes = result.boxes.xyxy.cpu().numpy()
            classes = result.boxes.cls.cpu().numpy()

            for box, class_id in zip(boxes, classes):
                predictions.append({
                    "class_id": int(class_id),
                    "box": tuple(float(value) for value in box)
                })

        total_predictions += len(predictions)
        matched_gt = set()

        for prediction in predictions:
            best_match_index = None
            best_iou = 0.0

            for gt_index, ground_truth in enumerate(ground_truths):
                if gt_index in matched_gt:
                    continue

                if prediction["class_id"] != ground_truth["class_id"]:
                    continue

                current_iou = box_iou(prediction["box"], ground_truth["box"])
                if current_iou > best_iou:
                    best_iou = current_iou
                    best_match_index = gt_index

            if best_match_index is not None and best_iou >= iou_threshold:
                true_positives += 1
                matched_gt.add(best_match_index)
                matched_ious.append(best_iou)
            else:
                false_positives += 1

    false_negatives = total_gt - true_positives
    precision = true_positives / total_predictions if total_predictions else 0.0
    recall = true_positives / total_gt if total_gt else 0.0
    f1_score = (
        2 * precision * recall / (precision + recall)
        if precision + recall > 0 else 0.0
    )
    mean_iou = sum(matched_ious) / len(matched_ious) if matched_ious else 0.0

    print("Evaluation results")
    print(f"Images: {len(image_paths)}")
    print(f"Ground-truth boxes: {total_gt}")
    print(f"Predicted boxes: {total_predictions}")
    print(f"True positives: {true_positives}")
    print(f"False positives: {false_positives}")
    print(f"False negatives: {false_negatives}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1 score: {f1_score:.4f}")
    print(f"Mean matched IoU: {mean_iou:.4f}")


def main():
    parser = argparse.ArgumentParser(description="KSA plate detector with English-only OCR")
    parser.add_argument("--model", default=str(DEFAULT_MODEL), help="Path to YOLO model, e.g. models/best.pt")
    parser.add_argument("--source", default="0", help="0 for webcam or path to video")
    parser.add_argument("--conf", type=float, default=0.35, help="YOLO confidence threshold")
    parser.add_argument("--iou", type=float, default=0.45, help="YOLO IoU threshold")
    parser.add_argument("--frame-skip", type=int, default=2, help="Process every Nth frame")
    parser.add_argument("--show", action="store_true", help="Show live window")
    parser.add_argument("--save", action="store_true", help="Save output video")
    parser.add_argument("--output", default="output.mp4", help="Output video path")
    parser.add_argument("--debug", action="store_true", help="Print OCR debug output")
    parser.add_argument("--eval", action="store_true", help="Evaluate model on YOLO test image/label folders")
    parser.add_argument("--test-images", default=str(DEFAULT_TEST_IMAGES), help="Folder containing test images")
    parser.add_argument("--test-labels", default=str(DEFAULT_TEST_LABELS), help="Folder containing YOLO label txt files")
    parser.add_argument("--eval-iou", type=float, default=0.5, help="IoU threshold used to count correct detections")
    args = parser.parse_args()

    if args.eval:
        evaluate_plate_model(args.model, args.test_images, args.test_labels, conf=args.conf, iou_threshold=args.eval_iou)
        return

    detector = YOLO(args.model)
    reader = easyocr.Reader(["en"], gpu=False)

    source = int(args.source) if str(args.source).isdigit() else args.source
    cap = cv2.VideoCapture(source)

    if not cap.isOpened():
        print("Could not open source")
        return

    # optional lower resolution for speed
    if str(args.source).isdigit():
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 480)
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 1 or fps > 120:
        fps = 25.0

    writer = None
    if args.save:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(args.output, fourcc, fps, (width, height))

    # separate memory for letters and digits
    plate_memory = defaultdict(lambda: {"letters": [], "digits": []})

    last_printed = {}
    cooldown = 2.0
    frame_idx = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        frame_idx += 1
        display = frame.copy()

        if frame_idx % args.frame_skip != 0:
            if writer is not None:
                writer.write(display)

            if args.show:
                cv2.imshow("KSA Plate Detection", display)
                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord("q")):
                    break
            continue

        results = detector.predict(frame, conf=args.conf, iou=args.iou, verbose=False)

        if results and len(results) > 0 and results[0].boxes is not None:
            boxes = results[0].boxes.xyxy.cpu().numpy()
            confs = results[0].boxes.conf.cpu().numpy()

            for box, det_conf in zip(boxes, confs):
                x1, y1, x2, y2 = map(int, box)

                x1 = max(0, x1)
                y1 = max(0, y1)
                x2 = min(frame.shape[1], x2)
                y2 = min(frame.shape[0], y2)

                if x2 <= x1 or y2 <= y1:
                    continue

                plate_crop = frame[y1:y2, x1:x2]
                if plate_crop.size == 0:
                    continue

                info = ocr_plate_english(reader, plate_crop, debug=args.debug)

                key = make_track_key(x1, y1, x2, y2)

                if len(info["letters"]) == 3:
                    plate_memory[key]["letters"].append(info["letters"])

                if 1 <= len(info["digits"]) <= 4:
                    plate_memory[key]["digits"].append(info["digits"])

                stable_letters = stable_vote(plate_memory[key]["letters"], keep=15, min_count=2)
                stable_digits = stable_vote(plate_memory[key]["digits"], keep=15, min_count=2)

                stable_text = ""
                if stable_letters and stable_digits and is_valid_plate_format(stable_letters, stable_digits):
                    stable_text = f"{stable_letters} {stable_digits}"

                draw_label(display, x1, y1, x2, y2, stable_text, float(det_conf))

                if stable_text:
                    now = time.time()
                    if stable_text not in last_printed or (now - last_printed[stable_text] > cooldown):
                        print(f"[PLATE] {stable_text} | det_conf={float(det_conf):.2f}")
                        last_printed[stable_text] = now

        if writer is not None:
            writer.write(display)

        if args.show:
            cv2.imshow("KSA Plate Detection", display)
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                break

    cap.release()
    if writer is not None:
        writer.release()
    if args.show:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
