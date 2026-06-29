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


def evaluate_plate_model(model_path, test_images, test_labels, conf=0.35, iou_threshold=0.5):
    """
    Evaluates the plate detector using YOLO-format labels.

    A test image is counted as correct only if every ground-truth plate in that
    image is matched by a predicted plate of the same class with IoU >= threshold.
    This creates a simple reviewer-friendly image-level accuracy report.
    """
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

    total_images = 0
    correct_images = 0
    incorrect_images = 0

    for image_path in image_paths:
        image = cv2.imread(str(image_path))
        if image is None:
            continue

        img_height, img_width = image.shape[:2]
        label_path = label_dir / f"{image_path.stem}.txt"
        ground_truths = load_yolo_labels(label_path, img_width, img_height)

        # Skip images that do not have ground-truth plate labels.
        if not ground_truths:
            continue

        result = detector.predict(
            str(image_path),
            conf=conf,
            iou=0.45,
            verbose=False
        )[0]

        predictions = []
        if result.boxes is not None:
            boxes = result.boxes.xyxy.cpu().numpy()
            classes = result.boxes.cls.cpu().numpy()

            for box, class_id in zip(boxes, classes):
                predictions.append({
                    "class_id": int(class_id),
                    "box": tuple(float(value) for value in box)
                })

        matched_predictions = set()
        all_ground_truths_matched = True

        for ground_truth in ground_truths:
            best_prediction_index = None
            best_iou = 0.0

            for prediction_index, prediction in enumerate(predictions):
                if prediction_index in matched_predictions:
                    continue

                if prediction["class_id"] != ground_truth["class_id"]:
                    continue

                current_iou = box_iou(prediction["box"], ground_truth["box"])
                if current_iou > best_iou:
                    best_iou = current_iou
                    best_prediction_index = prediction_index

            if best_prediction_index is not None and best_iou >= iou_threshold:
                matched_predictions.add(best_prediction_index)
            else:
                all_ground_truths_matched = False

        total_images += 1

        if all_ground_truths_matched:
            correct_images += 1
        else:
            incorrect_images += 1

    accuracy = (correct_images / total_images) * 100 if total_images > 0 else 0.0
    status = "PASS" if accuracy >= 85 else "FAIL"

    print("PLATE MODEL TEST COMPLETE")
    print("================================")
    print(f"Total Plate Images Tested : {total_images}")
    print(f"Correct Plate Predictions : {correct_images}")
    print(f"Incorrect Predictions     : {incorrect_images}")
    print(f"FINAL PLATE ACCURACY      : {accuracy:.2f}%")
    print(f"STATUS                    : {status}")

def main():
    parser = argparse.ArgumentParser(description="Evaluate KSA plate detector on labeled test images")
    parser.add_argument("--model", default=str(DEFAULT_MODEL), help="Path to YOLO model, e.g. models/best.pt")
    parser.add_argument("--conf", type=float, default=0.35, help="YOLO confidence threshold")
    parser.add_argument("--test-images", default=str(DEFAULT_TEST_IMAGES), help="Folder containing test images")
    parser.add_argument("--test-labels", default=str(DEFAULT_TEST_LABELS), help="Folder containing YOLO label txt files")
    parser.add_argument("--eval-iou", type=float, default=0.5, help="IoU threshold used to count correct detections")
    args = parser.parse_args()

    evaluate_plate_model(args.model, args.test_images, args.test_labels, conf=args.conf, iou_threshold=args.eval_iou)


if __name__ == "__main__":
    main()
