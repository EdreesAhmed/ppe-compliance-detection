import os
import cv2

IMAGES_DIR = "data/raw/sh17/images"
LABELS_DIR = "data/raw/sh17/labels"

OUT_POS = "data/processed/gloves/glove"
OUT_NEG = "data/processed/gloves/no_glove"

GLOVE_ID = 9
HAND_ID = 11

os.makedirs(OUT_POS, exist_ok=True)
os.makedirs(OUT_NEG, exist_ok=True)


def yolo_to_xyxy(line, img_w, img_h):
    parts = line.strip().split()

    class_id = int(parts[0])
    xc, yc, w, h = map(float, parts[1:])

    x1 = int((xc - w / 2) * img_w)
    y1 = int((yc - h / 2) * img_h)
    x2 = int((xc + w / 2) * img_w)
    y2 = int((yc + h / 2) * img_h)

    return class_id, (x1, y1, x2, y2)


def overlap_fraction(box_a, box_b):
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    x1 = max(ax1, bx1)
    y1 = max(ay1, by1)
    x2 = min(ax2, bx2)
    y2 = min(ay2, by2)

    if x2 <= x1 or y2 <= y1:
        return 0.0

    intersection = (x2 - x1) * (y2 - y1)

    area_a = (ax2 - ax1) * (ay2 - ay1)

    if area_a <= 0:
        return 0.0

    return intersection / area_a


def center_inside(inner_box, outer_box):
    ix1, iy1, ix2, iy2 = inner_box
    ox1, oy1, ox2, oy2 = outer_box

    cx = (ix1 + ix2) / 2
    cy = (iy1 + iy2) / 2

    return (
        ox1 <= cx <= ox2
        and oy1 <= cy <= oy2
    )


def padded_crop(image, box, padding=0.20):
    img_h, img_w = image.shape[:2]

    x1, y1, x2, y2 = box

    w = x2 - x1
    h = y2 - y1

    pad_x = int(w * padding)
    pad_y = int(h * padding)

    x1 = max(0, x1 - pad_x)
    y1 = max(0, y1 - pad_y)
    x2 = min(img_w, x2 + pad_x)
    y2 = min(img_h, y2 + pad_y)

    return image[y1:y2, x1:x2]


label_files = os.listdir(LABELS_DIR)

count_pos = 0
count_neg = 0

skipped_small_gloves = 0
skipped_small_hands = 0
skipped_gloved_hands = 0


for file_num, label_file in enumerate(label_files, start=1):

    if not label_file.endswith(".txt"):
        continue

    if file_num % 100 == 0:
        print(
            f"Processing {file_num}/{len(label_files)} "
            f"| glove={count_pos} "
            f"| no_glove={count_neg}"
        )

    base = os.path.splitext(label_file)[0]

    # Find corresponding image
    image_path = None

    for ext in [".jpg", ".jpeg", ".png"]:
        candidate = os.path.join(
            IMAGES_DIR,
            base + ext
        )

        if os.path.exists(candidate):
            image_path = candidate
            break

    if image_path is None:
        continue

    image = cv2.imread(image_path)

    if image is None:
        continue

    img_h, img_w = image.shape[:2]

    gloves = []
    hands = []

    label_path = os.path.join(
        LABELS_DIR,
        label_file
    )

    # Read annotations
    with open(label_path, "r") as f:

        for line in f:

            if not line.strip():
                continue

            class_id, box = yolo_to_xyxy(
                line,
                img_w,
                img_h
            )

            if class_id == GLOVE_ID:
                gloves.append(box)

            elif class_id == HAND_ID:
                hands.append(box)


    # --------------------------------------------------
    # POSITIVE EXAMPLES:
    # Use glove annotations directly
    # --------------------------------------------------

    for i, glove in enumerate(gloves):

        x1, y1, x2, y2 = glove

        width = x2 - x1
        height = y2 - y1

        if width < 30 or height < 30:
            skipped_small_gloves += 1
            continue

        crop = padded_crop(
            image,
            glove,
            padding=0.20
        )

        if crop.size == 0:
            continue

        output_path = os.path.join(
            OUT_POS,
            f"{base}__glove_{i}.jpg"
        )

        cv2.imwrite(
            output_path,
            crop
        )

        count_pos += 1


    # --------------------------------------------------
    # NEGATIVE EXAMPLES:
    # Use hands that are NOT associated with a glove
    # --------------------------------------------------

    for i, hand in enumerate(hands):

        x1, y1, x2, y2 = hand

        width = x2 - x1
        height = y2 - y1

        if width < 40 or height < 40:
            skipped_small_hands += 1
            continue

        glove_present = False

        for glove in gloves:

            if (
                center_inside(glove, hand)
                or overlap_fraction(hand, glove) > 0.10
            ):
                glove_present = True
                break

        if glove_present:
            skipped_gloved_hands += 1
            continue

        crop = padded_crop(
            image,
            hand,
            padding=0.20
        )

        if crop.size == 0:
            continue

        output_path = os.path.join(
            OUT_NEG,
            f"{base}__hand_{i}.jpg"
        )

        cv2.imwrite(
            output_path,
            crop
        )

        count_neg += 1


print()
print("Finished.")
print("Glove crops:", count_pos)
print("No-glove crops:", count_neg)
print("Skipped small gloves:", skipped_small_gloves)
print("Skipped small hands:", skipped_small_hands)
print("Skipped hands overlapping gloves:", skipped_gloved_hands)
