import os
import cv2

IMAGES_DIR = "data/raw/sh17/images"
LABELS_DIR = "data/raw/sh17/labels"

OUT_POS = "data/processed/helmet/helmet"
OUT_NEG = "data/processed/helmet/no_helmet"

FACE_ID = 3
HELMET_ID = 10
HEAD_ID = 12

os.makedirs(OUT_POS, exist_ok=True)
os.makedirs(OUT_NEG, exist_ok=True)


# --------------------------------------------------
# Convert YOLO annotation to pixel coordinates
# --------------------------------------------------

def yolo_to_xyxy(line, img_w, img_h):

    parts = line.strip().split()

    class_id = int(parts[0])

    xc, yc, w, h = map(
        float,
        parts[1:]
    )

    x1 = int(
        (xc - w / 2) * img_w
    )

    y1 = int(
        (yc - h / 2) * img_h
    )

    x2 = int(
        (xc + w / 2) * img_w
    )

    y2 = int(
        (yc + h / 2) * img_h
    )

    return (
        class_id,
        (x1, y1, x2, y2)
    )


# --------------------------------------------------
# Fraction of box A covered by box B
# --------------------------------------------------

def overlap_fraction(box_a, box_b):

    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    x1 = max(ax1, bx1)
    y1 = max(ay1, by1)

    x2 = min(ax2, bx2)
    y2 = min(ay2, by2)

    if x2 <= x1 or y2 <= y1:
        return 0.0

    intersection = (
        (x2 - x1)
        * (y2 - y1)
    )

    area_a = (
        (ax2 - ax1)
        * (ay2 - ay1)
    )

    if area_a <= 0:
        return 0.0

    return intersection / area_a


# --------------------------------------------------
# Check whether inner-box center lies inside outer box
# --------------------------------------------------

def center_inside(inner_box, outer_box):

    ix1, iy1, ix2, iy2 = inner_box
    ox1, oy1, ox2, oy2 = outer_box

    cx = (ix1 + ix2) / 2
    cy = (iy1 + iy2) / 2

    return (
        ox1 <= cx <= ox2
        and oy1 <= cy <= oy2
    )


# --------------------------------------------------
# Produce standardized head crop
#
# Goal:
# - whole head visible
# - extra room above head for helmet
# - some surrounding context
# - similar shape for every sample
# --------------------------------------------------

def make_standard_head_crop(
    image,
    head_box
):

    img_h, img_w = image.shape[:2]

    x1, y1, x2, y2 = head_box

    head_w = x2 - x1
    head_h = y2 - y1

    if head_w <= 0 or head_h <= 0:
        return None

    # Original head center
    center_x = (
        x1 + x2
    ) / 2

    center_y = (
        y1 + y2
    ) / 2

    # Add context around head
    crop_w = (
        head_w * 1.45
    )

    crop_h = (
        head_h * 1.55
    )

    # Ensure crop has roughly same shape
    # as live pose head crop:
    # width : height ≈ 1 : 1.15
    target_height = (
        crop_w * 1.15
    )

    if crop_h < target_height:
        crop_h = target_height

    target_width = (
        crop_h / 1.15
    )

    if crop_w < target_width:
        crop_w = target_width

    # Move crop slightly upward so there
    # is more space available for helmet
    center_y -= (
        0.12 * head_h
    )

    crop_x1 = int(
        center_x - crop_w / 2
    )

    crop_y1 = int(
        center_y - crop_h / 2
    )

    crop_x2 = int(
        center_x + crop_w / 2
    )

    crop_y2 = int(
        center_y + crop_h / 2
    )

    # Amount outside image
    left_pad = max(
        0,
        -crop_x1
    )

    top_pad = max(
        0,
        -crop_y1
    )

    right_pad = max(
        0,
        crop_x2 - img_w
    )

    bottom_pad = max(
        0,
        crop_y2 - img_h
    )

    # Clamp crop coordinates
    crop_x1 = max(
        0,
        crop_x1
    )

    crop_y1 = max(
        0,
        crop_y1
    )

    crop_x2 = min(
        img_w,
        crop_x2
    )

    crop_y2 = min(
        img_h,
        crop_y2
    )

    crop = image[
        crop_y1:crop_y2,
        crop_x1:crop_x2
    ]

    if crop.size == 0:
        return None

    # If crop reached image boundary,
    # add reflected padding rather than
    # shrinking the crop geometry.
    if (
        left_pad > 0
        or top_pad > 0
        or right_pad > 0
        or bottom_pad > 0
    ):

        crop = cv2.copyMakeBorder(
            crop,
            top_pad,
            bottom_pad,
            left_pad,
            right_pad,
            cv2.BORDER_REFLECT_101
        )

    return crop


# --------------------------------------------------
# Main dataset generation
# --------------------------------------------------

label_files = os.listdir(
    LABELS_DIR
)

count_pos = 0
count_neg = 0

skipped_small = 0
skipped_no_face = 0


for file_num, label_file in enumerate(
    label_files,
    start=1
):

    if not label_file.endswith(
        ".txt"
    ):
        continue

    if file_num % 100 == 0:

        print(
            f"Processing "
            f"{file_num}/{len(label_files)} "
            f"| helmet={count_pos} "
            f"| no_helmet={count_neg}"
        )

    base = os.path.splitext(
        label_file
    )[0]

    # --------------------------------------------------
    # Find matching image
    # --------------------------------------------------

    image_path = None

    for ext in [
        ".jpg",
        ".jpeg",
        ".png"
    ]:

        candidate = os.path.join(
            IMAGES_DIR,
            base + ext
        )

        if os.path.exists(
            candidate
        ):

            image_path = candidate

            break

    if image_path is None:
        continue

    image = cv2.imread(
        image_path
    )

    if image is None:
        continue

    img_h, img_w = image.shape[:2]

    heads = []
    helmets = []
    faces = []

    label_path = os.path.join(
        LABELS_DIR,
        label_file
    )

    # --------------------------------------------------
    # Read labels
    # --------------------------------------------------

    with open(
        label_path,
        "r"
    ) as f:

        for line in f:

            if not line.strip():
                continue

            class_id, box = yolo_to_xyxy(
                line,
                img_w,
                img_h
            )

            if class_id == HEAD_ID:

                heads.append(
                    box
                )

            elif class_id == HELMET_ID:

                helmets.append(
                    box
                )

            elif class_id == FACE_ID:

                faces.append(
                    box
                )


    # --------------------------------------------------
    # Process each head
    # --------------------------------------------------

    for i, head in enumerate(
        heads
    ):

        hx1, hy1, hx2, hy2 = head

        head_w = hx2 - hx1
        head_h = hy2 - hy1

        # Reject very tiny head annotations
        if (
            head_w < 50
            or head_h < 50
        ):

            skipped_small += 1
            continue


        # --------------------------------------------------
        # Check for helmet associated with this head
        # --------------------------------------------------

        helmet_present = False

        for helmet in helmets:

            if (
                overlap_fraction(
                    head,
                    helmet
                ) > 0.20
                or center_inside(
                    helmet,
                    head
                )
            ):

                helmet_present = True
                break


        # --------------------------------------------------
        # Negative samples require a face annotation
        #
        # This helps reject weird/occluded "head" boxes.
        # --------------------------------------------------

        if not helmet_present:

            face_present = False

            for face in faces:

                if center_inside(
                    face,
                    head
                ):

                    face_present = True
                    break

            if not face_present:

                skipped_no_face += 1
                continue


        # --------------------------------------------------
        # Create standardized crop
        # --------------------------------------------------

        crop = make_standard_head_crop(
            image,
            head
        )

        if crop is None:
            continue


        # --------------------------------------------------
        # Save crop
        # --------------------------------------------------

        if helmet_present:

            output_path = os.path.join(
                OUT_POS,
                f"{base}_{i}.jpg"
            )

            count_pos += 1

        else:

            output_path = os.path.join(
                OUT_NEG,
                f"{base}_{i}.jpg"
            )

            count_neg += 1


        cv2.imwrite(
            output_path,
            crop
        )


# --------------------------------------------------
# Final report
# --------------------------------------------------

print()
print("Finished.")

print(
    "Helmet crops:",
    count_pos
)

print(
    "No-helmet crops:",
    count_neg
)

print(
    "Skipped no-face heads:",
    skipped_no_face
)

print(
    "Skipped small heads:",
    skipped_small
)

