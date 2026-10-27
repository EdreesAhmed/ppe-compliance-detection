import os
import cv2
import numpy as np

from ultralytics import YOLO


# --------------------------------------------------
# Configuration
# --------------------------------------------------

IMAGE_PATH = "outputs/crops/person_crop.jpg"

OUTPUT_DIR = "outputs/regions"

POSE_MODEL = "yolo11n-pose.pt"

KEYPOINT_CONFIDENCE = 0.25

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)


# --------------------------------------------------
# COCO pose keypoint numbers
# --------------------------------------------------

NOSE = 0

LEFT_EYE = 1
RIGHT_EYE = 2

LEFT_EAR = 3
RIGHT_EAR = 4

LEFT_SHOULDER = 5
RIGHT_SHOULDER = 6

LEFT_ELBOW = 7
RIGHT_ELBOW = 8

LEFT_WRIST = 9
RIGHT_WRIST = 10

LEFT_HIP = 11
RIGHT_HIP = 12


# --------------------------------------------------
# Load image
# --------------------------------------------------

image = cv2.imread(
    IMAGE_PATH
)

if image is None:
    raise FileNotFoundError(
        f"Could not load {IMAGE_PATH}"
    )

img_h, img_w = image.shape[:2]

print(
    f"Image size: {img_w} x {img_h}"
)


# --------------------------------------------------
# Load YOLO pose model
# --------------------------------------------------

print(
    "Loading YOLO pose model..."
)

model = YOLO(
    POSE_MODEL
)


# --------------------------------------------------
# Run pose detection
# --------------------------------------------------

results = model(
    IMAGE_PATH,
    verbose=False
)

result = results[0]


if (
    result.keypoints is None
    or len(result.keypoints) == 0
):
    raise RuntimeError(
        "No pose detected."
    )


# --------------------------------------------------
# Choose highest-confidence person
# --------------------------------------------------

if result.boxes is not None:

    confidences = (
        result.boxes.conf
        .cpu()
        .numpy()
    )

    person_index = int(
        np.argmax(confidences)
    )

else:

    person_index = 0


keypoints = (
    result.keypoints.xy[
        person_index
    ]
    .cpu()
    .numpy()
)


if result.keypoints.conf is not None:

    kp_conf = (
        result.keypoints.conf[
            person_index
        ]
        .cpu()
        .numpy()
    )

else:

    kp_conf = np.ones(
        len(keypoints)
    )


# --------------------------------------------------
# Helper functions
# --------------------------------------------------

def valid_keypoint(index):

    x, y = keypoints[index]

    return (
        kp_conf[index]
        >= KEYPOINT_CONFIDENCE
        and x > 0
        and y > 0
    )


def clamp_box(
    x1,
    y1,
    x2,
    y2
):

    x1 = max(
        0,
        int(x1)
    )

    y1 = max(
        0,
        int(y1)
    )

    x2 = min(
        img_w,
        int(x2)
    )

    y2 = min(
        img_h,
        int(y2)
    )

    return (
        x1,
        y1,
        x2,
        y2
    )


def save_crop(
    name,
    box
):

    x1, y1, x2, y2 = box

    if (
        x2 <= x1
        or y2 <= y1
    ):
        print(
            f"Invalid {name} crop."
        )

        return False

    crop = image[
        y1:y2,
        x1:x2
    ]

    if crop.size == 0:
        return False

    path = os.path.join(
        OUTPUT_DIR,
        f"{name}.jpg"
    )

    cv2.imwrite(
        path,
        crop
    )

    print(
        f"Saved {name}: {path}"
    )

    return True


# --------------------------------------------------
# Estimate body scale
# --------------------------------------------------

if (
    valid_keypoint(LEFT_SHOULDER)
    and valid_keypoint(RIGHT_SHOULDER)
):

    left_shoulder = keypoints[
        LEFT_SHOULDER
    ]

    right_shoulder = keypoints[
        RIGHT_SHOULDER
    ]

    shoulder_width = abs(
        right_shoulder[0]
        - left_shoulder[0]
    )

else:

    shoulder_width = (
        img_w * 0.45
    )


shoulder_width = max(
    shoulder_width,
    img_w * 0.25
)

print(
    f"Estimated shoulder width: "
    f"{shoulder_width:.1f}"
)


# --------------------------------------------------
# HEAD REGION
# Used by helmet CNN
# --------------------------------------------------

face_points = []

for index in [
    NOSE,
    LEFT_EYE,
    RIGHT_EYE,
    LEFT_EAR,
    RIGHT_EAR
]:

    if valid_keypoint(index):

        face_points.append(
            keypoints[index]
        )


if len(face_points) >= 2:

    face_points = np.array(
        face_points
    )

    face_center = np.mean(
        face_points,
        axis=0
    )

else:

    face_center = np.array([
        img_w / 2,
        img_h * 0.12
    ])


head_width = (
    shoulder_width * 1.00
)

head_height = (
    shoulder_width * 1.15
)

head_center_x = (
    face_center[0]
)

head_center_y = (
    face_center[1]
    - 0.20 * head_height
)


head_box = clamp_box(

    head_center_x
    - head_width / 2,

    head_center_y
    - head_height / 2,

    head_center_x
    + head_width / 2,

    head_center_y
    + head_height / 2
)


# --------------------------------------------------
# FACE REGION
# Used by glasses CNN
# --------------------------------------------------

face_width = (
    shoulder_width * 0.60
)

face_height = (
    shoulder_width * 0.55
)


face_box = clamp_box(

    face_center[0]
    - face_width / 2,

    face_center[1]
    - face_height / 2,

    face_center[0]
    + face_width / 2,

    face_center[1]
    + face_height / 2
)


# --------------------------------------------------
# TORSO REGION
# Used by vest CNN
# --------------------------------------------------

if (
    valid_keypoint(LEFT_SHOULDER)
    and valid_keypoint(RIGHT_SHOULDER)
    and valid_keypoint(LEFT_HIP)
    and valid_keypoint(RIGHT_HIP)
):

    points = np.array([

        keypoints[
            LEFT_SHOULDER
        ],

        keypoints[
            RIGHT_SHOULDER
        ],

        keypoints[
            LEFT_HIP
        ],

        keypoints[
            RIGHT_HIP
        ]
    ])

    torso_x1 = np.min(
        points[:, 0]
    )

    torso_x2 = np.max(
        points[:, 0]
    )

    torso_y1 = np.min(
        points[:, 1]
    )

    torso_y2 = np.max(
        points[:, 1]
    )

    torso_width = (
        torso_x2
        - torso_x1
    )

    torso_height = (
        torso_y2
        - torso_y1
    )

    torso_box = clamp_box(

        torso_x1
        - 0.20 * torso_width,

        torso_y1
        - 0.10 * torso_height,

        torso_x2
        + 0.20 * torso_width,

        torso_y2
        + 0.10 * torso_height
    )

else:

    torso_box = clamp_box(

        img_w * 0.10,
        img_h * 0.20,

        img_w * 0.90,
        img_h * 0.65
    )


# --------------------------------------------------
# HAND REGION FUNCTION
# Used by glove CNN
# --------------------------------------------------

def make_hand_box(
    wrist_index,
    elbow_index,
    fallback_x
):

    hand_size = max(
        shoulder_width * 0.40,
        35
    )

    if valid_keypoint(
        wrist_index
    ):

        wrist = keypoints[
            wrist_index
        ].copy()

        # Move slightly beyond wrist toward hand
        if valid_keypoint(
            elbow_index
        ):

            elbow = keypoints[
                elbow_index
            ]

            direction = (
                wrist
                - elbow
            )

            center = (
                wrist
                + 0.20 * direction
            )

        else:

            center = wrist

    else:

        # Fallback if wrist not detected
        center = np.array([
            img_w * fallback_x,
            img_h * 0.58
        ])


    return clamp_box(

        center[0]
        - hand_size / 2,

        center[1]
        - hand_size / 2,

        center[0]
        + hand_size / 2,

        center[1]
        + hand_size / 2
    )


left_hand_box = make_hand_box(
    LEFT_WRIST,
    LEFT_ELBOW,
    0.20
)

right_hand_box = make_hand_box(
    RIGHT_WRIST,
    RIGHT_ELBOW,
    0.80
)


# --------------------------------------------------
# Save all regions
# --------------------------------------------------

save_crop(
    "head",
    head_box
)

save_crop(
    "face",
    face_box
)

save_crop(
    "torso",
    torso_box
)

save_crop(
    "left_hand",
    left_hand_box
)

save_crop(
    "right_hand",
    right_hand_box
)


# --------------------------------------------------
# Create preview image
# --------------------------------------------------

preview = image.copy()


regions = {

    "HEAD":
        head_box,

    "FACE":
        face_box,

    "TORSO":
        torso_box,

    "LEFT HAND":
        left_hand_box,

    "RIGHT HAND":
        right_hand_box
}


for name, box in regions.items():

    x1, y1, x2, y2 = box

    cv2.rectangle(
        preview,
        (x1, y1),
        (x2, y2),
        (0, 255, 0),
        2
    )

    cv2.putText(
        preview,
        name,
        (
            x1,
            max(
                y1 - 5,
                15
            )
        ),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.40,
        (0, 255, 0),
        1
    )


preview_path = os.path.join(
    OUTPUT_DIR,
    "regions_preview.jpg"
)

cv2.imwrite(
    preview_path,
    preview
)


print()
print(
    "Region extraction complete."
)

print(
    "Preview saved to:"
)

print(
    preview_path
)
