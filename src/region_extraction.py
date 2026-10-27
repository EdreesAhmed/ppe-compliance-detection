import os
import cv2
import numpy as np

from ultralytics import YOLO


# ============================================================
# CONFIGURATION
# ============================================================

IMAGE_PATH = "data/raw/person.jpg"

PERSON_MODEL_PATH = "yolo11n.pt"
POSE_MODEL_PATH = "yolo11n-pose.pt"


# ------------------------------------------------------------
# Person crop outputs
# ------------------------------------------------------------

PERSON_OUTPUT_DIR = "outputs/crops"

PERSON_CROP_PATH = os.path.join(
    PERSON_OUTPUT_DIR,
    "person_crop.jpg"
)

PERSON_PREVIEW_PATH = os.path.join(
    PERSON_OUTPUT_DIR,
    "person_crop_preview.jpg"
)


# ------------------------------------------------------------
# PPE region outputs
# ------------------------------------------------------------

REGION_OUTPUT_DIR = "outputs/regions"

REGION_PREVIEW_PATH = os.path.join(
    REGION_OUTPUT_DIR,
    "regions_preview.jpg"
)


os.makedirs(
    PERSON_OUTPUT_DIR,
    exist_ok=True
)

os.makedirs(
    REGION_OUTPUT_DIR,
    exist_ok=True
)


# ============================================================
# PERSON-CROP SETTINGS
# ============================================================

SIDE_PADDING = 0.10
TOP_PADDING = 0.15
BOTTOM_PADDING = 0.05


# ============================================================
# POSE SETTINGS
# ============================================================

KEYPOINT_CONFIDENCE = 0.25


# COCO keypoints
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


# ============================================================
# STAGE 1
# PERSON DETECTION + PADDED PERSON CROP
# ============================================================

def crop_person():

    print()
    print(
        "========== PERSON DETECTION =========="
    )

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


    # --------------------------------------------------------
    # Load person detector
    # --------------------------------------------------------

    model = YOLO(
        PERSON_MODEL_PATH
    )


    # COCO class 0 = person
    results = model.predict(
        source=image,
        classes=[0],
        conf=0.25,
        verbose=False
    )


    # --------------------------------------------------------
    # Select highest-confidence person
    # --------------------------------------------------------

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


    # --------------------------------------------------------
    # Original YOLO bounding box
    # --------------------------------------------------------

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


    # --------------------------------------------------------
    # Padding
    # --------------------------------------------------------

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


    # Clamp to ORIGINAL image bounds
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


    # --------------------------------------------------------
    # Crop person
    # --------------------------------------------------------

    person_crop = image[
        py1:py2,
        px1:px2
    ]


    if person_crop.size == 0:

        raise RuntimeError(
            "Person crop is empty."
        )


    cv2.imwrite(
        PERSON_CROP_PATH,
        person_crop
    )


    # --------------------------------------------------------
    # Person preview
    # --------------------------------------------------------

    preview = image.copy()


    # Original YOLO box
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
        (
            x1,
            max(
                20,
                y1 - 8
            )
        ),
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
            max(
                20,
                py1 - 8
            )
        ),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 0, 255),
        2
    )


    cv2.imwrite(
        PERSON_PREVIEW_PATH,
        preview
    )


    print()

    print(
        "Saved padded person crop:"
    )

    print(
        PERSON_CROP_PATH
    )

    print(
        "Saved person preview:"
    )

    print(
        PERSON_PREVIEW_PATH
    )


# ============================================================
# STAGE 2
# POSE-BASED PPE REGION EXTRACTION
# ============================================================

def extract_regions():

    print()
    print(
        "========== PPE REGION EXTRACTION =========="
    )


    # --------------------------------------------------------
    # Load the SAVED person crop
    #
    # Keeping this step preserves the behavior of the original
    # two-script pipeline.
    # --------------------------------------------------------

    image = cv2.imread(
        PERSON_CROP_PATH
    )


    if image is None:

        raise FileNotFoundError(
            f"Could not load {PERSON_CROP_PATH}"
        )


    img_h, img_w = image.shape[:2]


    print(
        f"Person crop size: "
        f"{img_w} x {img_h}"
    )


    # --------------------------------------------------------
    # Load pose model
    # --------------------------------------------------------

    print(
        "Loading YOLO pose model..."
    )

    model = YOLO(
        POSE_MODEL_PATH
    )


    results = model(
        PERSON_CROP_PATH,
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


    # --------------------------------------------------------
    # Highest-confidence detected person
    # --------------------------------------------------------

    if result.boxes is not None:

        confidences = (
            result.boxes.conf
            .cpu()
            .numpy()
        )

        person_index = int(
            np.argmax(
                confidences
            )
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


    # ========================================================
    # HELPER FUNCTIONS
    # ========================================================

    def valid_keypoint(index):

        x, y = keypoints[
            index
        ]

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
            REGION_OUTPUT_DIR,
            f"{name}.jpg"
        )


        cv2.imwrite(
            path,
            crop
        )


        print(
            f"Saved {name}: "
            f"{path}"
        )


        return True


    # ========================================================
    # BODY SCALE
    # ========================================================

    if (
        valid_keypoint(
            LEFT_SHOULDER
        )
        and valid_keypoint(
            RIGHT_SHOULDER
        )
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


    # ========================================================
    # HEAD REGION
    # Helmet CNN
    # ========================================================

    face_points = []


    for index in [
        NOSE,
        LEFT_EYE,
        RIGHT_EYE,
        LEFT_EAR,
        RIGHT_EAR
    ]:

        if valid_keypoint(
            index
        ):

            face_points.append(
                keypoints[
                    index
                ]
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


    # Tuned helmet crop geometry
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


    # ========================================================
    # FACE REGION
    # Glasses CNN
    # ========================================================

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


    # ========================================================
    # TORSO REGION
    # Vest CNN
    # ========================================================

    if (
        valid_keypoint(
            LEFT_SHOULDER
        )
        and valid_keypoint(
            RIGHT_SHOULDER
        )
        and valid_keypoint(
            LEFT_HIP
        )
        and valid_keypoint(
            RIGHT_HIP
        )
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


    # ========================================================
    # HAND REGIONS
    # Glove CNN
    # ========================================================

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


    # ========================================================
    # SAVE CROPS
    # ========================================================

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


    # ========================================================
    # PREVIEW IMAGE
    # ========================================================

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


    cv2.imwrite(
        REGION_PREVIEW_PATH,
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
        REGION_PREVIEW_PATH
    )


# ============================================================
# COMPLETE PREPROCESSING PIPELINE
# ============================================================

def main():

    print()
    print(
        "=========================================="
    )

    print(
        "PPE REGION EXTRACTION PIPELINE"
    )

    print(
        "=========================================="
    )


    crop_person()

    extract_regions()


    print()

    print(
        "=========================================="
    )

    print(
        "PREPROCESSING COMPLETE"
    )

    print(
        "=========================================="
    )


if __name__ == "__main__":

    main()
