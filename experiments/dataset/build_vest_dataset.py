import os
import cv2

IMAGES_DIR = "data/raw/sh17/images"
LABELS_DIR = "data/raw/sh17/labels"

OUT_POS = "data/processed/vest/vest"
OUT_NEG = "data/processed/vest/no_vest"

PERSON_ID = 0
SAFETY_SUIT_ID = 15
VEST_ID = 16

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

    return class_id, x1, y1, x2, y2


def center_inside(inner_box, outer_box):
    ix1, iy1, ix2, iy2 = inner_box
    ox1, oy1, ox2, oy2 = outer_box

    cx = (ix1 + ix2) / 2
    cy = (iy1 + iy2) / 2

    return (
        ox1 <= cx <= ox2
        and oy1 <= cy <= oy2
    )


label_files = os.listdir(LABELS_DIR)

count_pos = 0
count_neg = 0
skipped_small = 0
skipped_safety_suit = 0


for file_num, label_file in enumerate(label_files, start=1):

    if not label_file.endswith(".txt"):
        continue

    if file_num % 100 == 0:
        print(
            f"Processing {file_num}/{len(label_files)} "
            f"| vest={count_pos} "
            f"| no_vest={count_neg} "
            f"| suit_skipped={skipped_safety_suit}"
        )

    base = os.path.splitext(label_file)[0]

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

    persons = []
    vests = []
    safety_suits = []

    label_path = os.path.join(
        LABELS_DIR,
        label_file
    )

    with open(label_path, "r") as f:

        for line in f:

            if not line.strip():
                continue

            class_id, x1, y1, x2, y2 = yolo_to_xyxy(
                line,
                img_w,
                img_h
            )

            box = (x1, y1, x2, y2)

            if class_id == PERSON_ID:
                persons.append(box)

            elif class_id == VEST_ID:
                vests.append(box)

            elif class_id == SAFETY_SUIT_ID:
                safety_suits.append(box)

    for i, person in enumerate(persons):

        px1, py1, px2, py2 = person

        px1 = max(0, px1)
        py1 = max(0, py1)
        px2 = min(img_w, px2)
        py2 = min(img_h, py2)

        person_w = px2 - px1
        person_h = py2 - py1

        if person_w <= 0 or person_h <= 0:
            continue

        # Create torso crop
        torso_x1 = int(px1 + 0.10 * person_w)
        torso_x2 = int(px1 + 0.90 * person_w)

        torso_y1 = int(py1 + 0.15 * person_h)
        torso_y2 = int(py1 + 0.70 * person_h)

        torso_x1 = max(0, torso_x1)
        torso_y1 = max(0, torso_y1)
        torso_x2 = min(img_w, torso_x2)
        torso_y2 = min(img_h, torso_y2)

        torso_w = torso_x2 - torso_x1
        torso_h = torso_y2 - torso_y1

        if torso_w < 60 or torso_h < 80:
            skipped_small += 1
            continue

        # Check whether this person has a safety suit
        safety_suit_present = False

        for suit in safety_suits:
            if center_inside(suit, person):
                safety_suit_present = True
                break

        # Do not use safety-suit examples at all
        if safety_suit_present:
            skipped_safety_suit += 1
            continue

        crop = image[
            torso_y1:torso_y2,
            torso_x1:torso_x2
        ]

        if crop.size == 0:
            continue

        # Check whether this person has a safety vest
        vest_present = False

        for vest in vests:
            if center_inside(vest, person):
                vest_present = True
                break

        if vest_present:

            out_path = os.path.join(
                OUT_POS,
                f"{base}_{i}.jpg"
            )

            count_pos += 1

        else:

            out_path = os.path.join(
                OUT_NEG,
                f"{base}_{i}.jpg"
            )

            count_neg += 1

        cv2.imwrite(out_path, crop)


print()
print("Finished.")
print("Vest crops:", count_pos)
print("No-vest crops:", count_neg)
print("Skipped safety-suit people:", skipped_safety_suit)
print("Skipped small torso crops:", skipped_small)
