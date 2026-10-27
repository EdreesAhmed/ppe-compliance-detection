from ultralytics import YOLO
import cv2
import os


# --------------------------------------------------
# Paths
# --------------------------------------------------

IMAGE_PATH = "data/raw/person.jpg"
MODEL_PATH = "yolo11n.pt"

OUTPUT_DIR = "outputs/crops"
OUTPUT_PATH = os.path.join(
    OUTPUT_DIR,
    "person_crop.jpg"
)

PREVIEW_PATH = os.path.join(
    OUTPUT_DIR,
    "person_crop_preview.jpg"
)

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)


# --------------------------------------------------
# Person crop padding
#
# Padding is taken from the ORIGINAL image.
# This gives the head detector real space above
# the worker instead of artificial padding.
# --------------------------------------------------

SIDE_PADDING = 0.10
TOP_PADDING = 0.15
BOTTOM_PADDING = 0.05


# --------------------------------------------------
# Load image
# --------------------------------------------------

image = cv2.imread(
    IMAGE_PATH
)

if image is None:
    raise FileNotFoundError(
        f"Could not read image: {IMAGE_PATH}"
    )

img_h, img_w = image.shape[:2]

print(
    f"Original image size: "
    f"{img_w} x {img_h}"
)


# --------------------------------------------------
# Load YOLO
# --------------------------------------------------

model = YOLO(
    MODEL_PATH
)


# --------------------------------------------------
# Detect people only
#
# COCO class 0 = person
# --------------------------------------------------

results = model.predict(
    source=image,
    classes=[0],
    conf=0.25,
    verbose=False
)


# --------------------------------------------------
# Find highest-confidence person
# --------------------------------------------------

best_box = None
best_conf = -1.0


for result in results:

    if result.boxes is None:
        continue

    for box in result.boxes:

        confidence = float(
            box.conf[0]
        )

        if confidence > best_conf:

            coordinates = (
                box.xyxy[0]
                .cpu()
                .numpy()
            )

            best_box = coordinates
            best_conf = confidence


if best_box is None:

    raise RuntimeError(
        "No person detected."
    )


# --------------------------------------------------
# Original YOLO bounding box
# --------------------------------------------------

x1, y1, x2, y2 = best_box

x1 = int(x1)
y1 = int(y1)
x2 = int(x2)
y2 = int(y2)

person_w = x2 - x1
person_h = y2 - y1


print()
print(
    "YOLO person box:"
)

print(
    f"x1={x1}, y1={y1}, "
    f"x2={x2}, y2={y2}"
)

print(
    f"Person box size: "
    f"{person_w} x {person_h}"
)

print(
    f"Confidence: "
    f"{best_conf:.3f}"
)


# --------------------------------------------------
# Calculate padding
# --------------------------------------------------

side_pad = int(
    person_w
    * SIDE_PADDING
)

top_pad = int(
    person_h
    * TOP_PADDING
)

bottom_pad = int(
    person_h
    * BOTTOM_PADDING
)


# --------------------------------------------------
# Expand bounding box
#
# Clamp to original image boundaries.
# --------------------------------------------------

px1 = max(
    0,
    x1 - side_pad
)

py1 = max(
    0,
    y1 - top_pad
)

px2 = min(
    img_w,
    x2 + side_pad
)

py2 = min(
    img_h,
    y2 + bottom_pad
)


print()
print(
    "Padded person box:"
)

print(
    f"x1={px1}, y1={py1}, "
    f"x2={px2}, y2={py2}"
)

print(
    "Padded crop size: "
    f"{px2 - px1} x "
    f"{py2 - py1}"
)


# --------------------------------------------------
# Crop padded person from ORIGINAL image
# --------------------------------------------------

person_crop = image[
    py1:py2,
    px1:px2
]


if person_crop.size == 0:

    raise RuntimeError(
        "Person crop is empty."
    )


# --------------------------------------------------
# Save padded person crop
# --------------------------------------------------

cv2.imwrite(
    OUTPUT_PATH,
    person_crop
)


# --------------------------------------------------
# Create preview on original image
#
# Green = original YOLO person box
# Red   = padded crop
# --------------------------------------------------

preview = image.copy()

# Original box
cv2.rectangle(
    preview,
    (x1, y1),
    (x2, y2),
    (0, 255, 0),
    2
)

# Padded box
cv2.rectangle(
    preview,
    (px1, py1),
    (px2, py2),
    (0, 0, 255),
    2
)

cv2.putText(
    preview,
    "YOLO person",
    (x1, max(20, y1 - 8)),
    cv2.FONT_HERSHEY_SIMPLEX,
    0.6,
    (0, 255, 0),
    2
)

cv2.putText(
    preview,
    "Padded crop",
    (
        px1,
        max(20, py1 - 8)
    ),
    cv2.FONT_HERSHEY_SIMPLEX,
    0.6,
    (0, 0, 255),
    2
)

cv2.imwrite(
    PREVIEW_PATH,
    preview
)


# --------------------------------------------------
# Finished
# --------------------------------------------------

print()
print(
    "Saved padded person crop to:"
)

print(
    OUTPUT_PATH
)

print()

print(
    "Saved crop preview to:"
)

print(
    PREVIEW_PATH
)
