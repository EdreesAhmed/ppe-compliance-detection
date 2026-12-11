import time
from collections import deque

import cv2
import numpy as np
import torch

from PIL import Image
from ultralytics import YOLO

from predict_ppe import (
    helmet_model,
    glasses_model,
    vest_model,
    glove_model,
    decision,
    device,
    transform
)

from multi_frame_decision import (
    aggregate_worker
)


# ============================================================
# SETTINGS
# ============================================================

# Camera detected automatically

CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480

# Run the neural-network pipeline every 0.5 seconds.
# The video itself still displays continuously.
SAMPLE_INTERVAL = 0.50

NUM_VERIFICATION_FRAMES = 5

PERSON_MODEL_PATH = "yolo11n.pt"
POSE_MODEL_PATH = "yolo11n-pose.pt"

PERSON_CONF_MIN = 0.50
POSE_CONF_MIN = 0.40
KEYPOINT_CONF_MIN = 0.30


# Person crop padding
SIDE_PADDING = 0.10
TOP_PADDING = 0.15
BOTTOM_PADDING = 0.05


# ============================================================
# COCO POSE KEYPOINTS
# ============================================================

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
# COLORS
# BGR FORMAT
# ============================================================

COLOR_PASS = (
    60,
    210,
    80
)

COLOR_FAIL = (
    70,
    70,
    240
)

COLOR_UNCERTAIN = (
    40,
    210,
    240
)

COLOR_WHITE = (
    240,
    240,
    240
)

COLOR_GRAY = (
    150,
    150,
    150
)

COLOR_DARK = (
    28,
    28,
    28
)

COLOR_PANEL = (
    38,
    38,
    38
)

COLOR_PERSON = (
    255,
    160,
    40
)

COLOR_REGION = (
    80,
    220,
    120
)


# ============================================================
# LOAD YOLO MODELS ONCE
# ============================================================

print()
print(
    "Loading live YOLO models..."
)

person_detector = YOLO(
    PERSON_MODEL_PATH
)

pose_detector = YOLO(
    POSE_MODEL_PATH
)

print(
    "Live YOLO models loaded."
)


# ============================================================
# HELPER
# ============================================================

def status_color(status):

    if status == "PASS":

        return COLOR_PASS

    if status == "FAIL":

        return COLOR_FAIL

    if status == "UNCERTAIN":

        return COLOR_UNCERTAIN

    return COLOR_GRAY


# ============================================================
# CNN PREDICTION DIRECTLY FROM IMAGE CROP
# ============================================================

def predict_crop(
    model,
    crop,
    positive_class
):

    if (
        crop is None
        or crop.size == 0
    ):

        return None


    rgb = cv2.cvtColor(
        crop,
        cv2.COLOR_BGR2RGB
    )


    image = Image.fromarray(
        rgb
    )


    tensor = transform(
        image
    )

    tensor = (
        tensor
        .unsqueeze(0)
        .to(device)
    )


    with torch.no_grad():

        output = model(
            tensor
        )

        probabilities = torch.softmax(
            output,
            dim=1
        )


    return float(
        probabilities[
            0,
            positive_class
        ]
    )


# ============================================================
# PERSON DETECTION
# ============================================================

def detect_person(frame):

    results = person_detector.predict(
        source=frame,
        classes=[0],
        conf=0.25,
        verbose=False
    )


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

                best_conf = confidence

                best_box = (
                    box.xyxy[0]
                    .cpu()
                    .numpy()
                )


    if (
        best_box is None
        or best_conf < PERSON_CONF_MIN
    ):

        return None


    h, w = frame.shape[:2]


    x1, y1, x2, y2 = best_box


    x1 = max(
        0,
        int(x1)
    )

    y1 = max(
        0,
        int(y1)
    )

    x2 = min(
        w,
        int(x2)
    )

    y2 = min(
        h,
        int(y2)
    )


    if (
        x2 <= x1
        or y2 <= y1
    ):

        return None


    return {
        "box": (
            x1,
            y1,
            x2,
            y2
        ),
        "confidence": best_conf
    }


# ============================================================
# PADDED PERSON CROP
# ============================================================

def make_person_crop(
    frame,
    person_box
):

    img_h, img_w = frame.shape[:2]

    x1, y1, x2, y2 = person_box


    person_w = (
        x2 - x1
    )

    person_h = (
        y2 - y1
    )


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


    crop = frame[
        py1:py2,
        px1:px2
    ]


    if crop.size == 0:

        return None


    return {
        "crop": crop,
        "box": (
            px1,
            py1,
            px2,
            py2
        ),
        "origin": (
            px1,
            py1
        )
    }


# ============================================================
# POSE DETECTION
# ============================================================

def detect_pose(
    person_crop
):

    results = pose_detector.predict(
        source=person_crop,
        conf=0.25,
        verbose=False
    )


    if len(results) == 0:

        return None


    result = results[0]


    if (
        result.keypoints is None
        or len(result.keypoints) == 0
    ):

        return None


    if (
        result.boxes is not None
        and len(result.boxes) > 0
    ):

        pose_confidences = (
            result.boxes.conf
            .cpu()
            .numpy()
        )


        person_index = int(
            np.argmax(
                pose_confidences
            )
        )


        pose_conf = float(
            pose_confidences[
                person_index
            ]
        )


    else:

        person_index = 0
        pose_conf = 0.0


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


    return {
        "keypoints": keypoints,
        "confidence": kp_conf,
        "pose_confidence": pose_conf
    }


# ============================================================
# HUMAN / POSE VALIDATION
#
# This prevents us from running the PPE classifiers on random
# objects simply because YOLO produced a person-like box.
# ============================================================

def validate_pose(
    pose_data
):

    if pose_data is None:

        return False, (
            "NO HUMAN POSE"
        )


    if (
        pose_data[
            "pose_confidence"
        ]
        < POSE_CONF_MIN
    ):

        return False, (
            "LOW POSE CONFIDENCE"
        )


    keypoints = pose_data[
        "keypoints"
    ]

    kp_conf = pose_data[
        "confidence"
    ]


    def valid(index):

        x, y = keypoints[
            index
        ]


        return (
            kp_conf[index]
            >= KEYPOINT_CONF_MIN
            and x > 0
            and y > 0
        )


    valid_count = sum(

        valid(i)

        for i in range(
            min(
                13,
                len(keypoints)
            )
        )
    )


    face_count = sum(

        valid(i)

        for i in [
            NOSE,
            LEFT_EYE,
            RIGHT_EYE,
            LEFT_EAR,
            RIGHT_EAR
        ]
    )


    shoulders_ok = (
        valid(
            LEFT_SHOULDER
        )
        and valid(
            RIGHT_SHOULDER
        )
    )


    at_least_one_hip = (
        valid(
            LEFT_HIP
        )
        or valid(
            RIGHT_HIP
        )
    )


    both_wrists = (
        valid(
            LEFT_WRIST
        )
        and valid(
            RIGHT_WRIST
        )
    )


    if valid_count < 8:

        return False, (
            "MOVE BACK - BODY NOT CLEAR"
        )


    if face_count < 2:

        return False, (
            "FACE NOT CLEAR"
        )


    if not shoulders_ok:

        return False, (
            "SHOULDERS NOT VISIBLE"
        )


    if not at_least_one_hip:

        return False, (
            "MOVE BACK - TORSO NOT VISIBLE"
        )


    if not both_wrists:

        return False, (
            "SHOW BOTH HANDS"
        )


    return True, (
        "POSE VERIFIED"
    )


# ============================================================
# REGION EXTRACTION
# ============================================================

def extract_regions(
    person_crop,
    pose_data
):

    keypoints = pose_data[
        "keypoints"
    ]

    kp_conf = pose_data[
        "confidence"
    ]


    img_h, img_w = (
        person_crop.shape[:2]
    )


    def valid(index):

        x, y = keypoints[
            index
        ]


        return (
            kp_conf[index]
            >= KEYPOINT_CONF_MIN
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


    # --------------------------------------------------------
    # Shoulder width
    # --------------------------------------------------------

    if (
        valid(
            LEFT_SHOULDER
        )
        and valid(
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


    # --------------------------------------------------------
    # Face center
    # --------------------------------------------------------

    face_points = []


    for index in [
        NOSE,
        LEFT_EYE,
        RIGHT_EYE,
        LEFT_EAR,
        RIGHT_EAR
    ]:

        if valid(
            index
        ):

            face_points.append(
                keypoints[
                    index
                ]
            )


    if len(face_points) >= 2:

        face_center = np.mean(
            np.array(
                face_points
            ),
            axis=0
        )


    else:

        face_center = np.array([
            img_w / 2,
            img_h * 0.12
        ])


    # --------------------------------------------------------
    # HEAD
    # --------------------------------------------------------

    head_width = (
        shoulder_width
        * 0.80
    )

    head_height = (
        shoulder_width
        * 0.95
    )


    head_center_x = (
        face_center[0]
    )

    head_center_y = (
        face_center[1]
        - 0.20
        * head_height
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


    # --------------------------------------------------------
    # FACE
    # --------------------------------------------------------

    face_width = (
        shoulder_width
        * 0.60
    )

    face_height = (
        shoulder_width
        * 0.55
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


    # --------------------------------------------------------
    # TORSO
    # --------------------------------------------------------

    if (
        valid(
            LEFT_SHOULDER
        )
        and valid(
            RIGHT_SHOULDER
        )
        and valid(
            LEFT_HIP
        )
        and valid(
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
            - 0.20
            * torso_width,

            torso_y1
            - 0.10
            * torso_height,

            torso_x2
            + 0.20
            * torso_width,

            torso_y2
            + 0.10
            * torso_height
        )


    else:

        torso_box = clamp_box(

            img_w * 0.10,
            img_h * 0.20,

            img_w * 0.90,
            img_h * 0.65
        )


    # --------------------------------------------------------
    # HANDS
    # --------------------------------------------------------

    def make_hand_box(
        wrist_index,
        elbow_index,
        fallback_x
    ):

        hand_size = max(
            shoulder_width
            * 0.40,
            35
        )


        if valid(
            wrist_index
        ):

            wrist = keypoints[
                wrist_index
            ].copy()


            if valid(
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
                    + 0.20
                    * direction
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


    left_hand_box = (
        make_hand_box(
            LEFT_WRIST,
            LEFT_ELBOW,
            0.20
        )
    )


    right_hand_box = (
        make_hand_box(
            RIGHT_WRIST,
            RIGHT_ELBOW,
            0.80
        )
    )


    boxes = {

        "Head":
            head_box,

        "Face":
            face_box,

        "Torso":
            torso_box,

        "Left hand":
            left_hand_box,

        "Right hand":
            right_hand_box
    }


    crops = {}


    for name, box in (
        boxes.items()
    ):

        x1, y1, x2, y2 = box


        crops[name] = (
            person_crop[
                y1:y2,
                x1:x2
            ].copy()
        )


    return (
        crops,
        boxes
    )


# ============================================================
# CLASSIFY ALL PPE
# ============================================================

def classify_ppe(crops):

    confidences = {}


    confidences[
        "Helmet"
    ] = predict_crop(
        helmet_model,
        crops["Head"],
        positive_class=0
    )


    confidences[
        "Glasses"
    ] = predict_crop(
        glasses_model,
        crops["Face"],
        positive_class=0
    )


    confidences[
        "Vest"
    ] = predict_crop(
        vest_model,
        crops["Torso"],
        positive_class=1
    )


    confidences[
        "Left glove"
    ] = predict_crop(
        glove_model,
        crops["Left hand"],
        positive_class=0
    )


    confidences[
        "Right glove"
    ] = predict_crop(
        glove_model,
        crops["Right hand"],
        positive_class=0
    )


    statuses = {

        "Helmet":
            decision(
                confidences[
                    "Helmet"
                ],
                "helmet"
            ),

        "Glasses":
            decision(
                confidences[
                    "Glasses"
                ],
                "glasses"
            ),

        "Vest":
            decision(
                confidences[
                    "Vest"
                ],
                "vest"
            ),

        "Left glove":
            decision(
                confidences[
                    "Left glove"
                ],
                "glove"
            ),

        "Right glove":
            decision(
                confidences[
                    "Right glove"
                ],
                "glove"
            )
    }


    return (
        confidences,
        statuses
    )


# ============================================================
# PROCESS ONE VERIFICATION FRAME
# ============================================================

def process_frame(frame):

    result = {

        "valid_person": False,

        "message":
            "SEARCHING FOR PERSON",

        "person_box":
            None,

        "padded_box":
            None,

        "person_conf":
            None,

        "pose_conf":
            None,

        "region_boxes":
            {},

        "crops":
            {},

        "confidences":
            {},

        "statuses":
            {}
    }


    # --------------------------------------------------------
    # Person detection
    # --------------------------------------------------------

    person = detect_person(
        frame
    )


    if person is None:

        result[
            "message"
        ] = "NO PERSON DETECTED"

        return result


    result[
        "person_box"
    ] = person[
        "box"
    ]


    result[
        "person_conf"
    ] = person[
        "confidence"
    ]


    # --------------------------------------------------------
    # Person crop
    # --------------------------------------------------------

    crop_data = make_person_crop(
        frame,
        person["box"]
    )


    if crop_data is None:

        result[
            "message"
        ] = "INVALID PERSON CROP"

        return result


    result[
        "padded_box"
    ] = crop_data[
        "box"
    ]


    person_crop = crop_data[
        "crop"
    ]


    # --------------------------------------------------------
    # Pose
    # --------------------------------------------------------

    pose_data = detect_pose(
        person_crop
    )


    valid_pose, message = (
        validate_pose(
            pose_data
        )
    )


    result[
        "message"
    ] = message


    if pose_data is not None:

        result[
            "pose_conf"
        ] = pose_data[
            "pose_confidence"
        ]


    if not valid_pose:

        return result


    # --------------------------------------------------------
    # Regions
    # --------------------------------------------------------

    crops, region_boxes = (
        extract_regions(
            person_crop,
            pose_data
        )
    )


    result[
        "crops"
    ] = crops


    # Convert region coordinates from person crop
    # into original webcam coordinates.

    origin_x, origin_y = (
        crop_data[
            "origin"
        ]
    )


    mapped_boxes = {}


    for name, box in (
        region_boxes.items()
    ):

        x1, y1, x2, y2 = box


        mapped_boxes[
            name
        ] = (

            x1 + origin_x,
            y1 + origin_y,

            x2 + origin_x,
            y2 + origin_y
        )


    result[
        "region_boxes"
    ] = mapped_boxes


    # --------------------------------------------------------
    # CNNs
    # --------------------------------------------------------

    confidences, statuses = (
        classify_ppe(
            crops
        )
    )


    result[
        "confidences"
    ] = confidences


    result[
        "statuses"
    ] = statuses


    result[
        "valid_person"
    ] = True


    result[
        "message"
    ] = "PERSON VERIFIED"


    return result


# ============================================================
# DRAW CAMERA OVERLAYS
# ============================================================

def draw_camera_overlay(
    frame,
    result
):

    output = frame.copy()


    if result[
        "person_box"
    ] is not None:

        x1, y1, x2, y2 = (
            result[
                "person_box"
            ]
        )


        cv2.rectangle(
            output,
            (x1, y1),
            (x2, y2),
            COLOR_PERSON,
            2
        )


        if (
            result[
                "person_conf"
            ]
            is not None
        ):

            cv2.putText(
                output,
                (
                    "PERSON "
                    f"{result['person_conf']:.2f}"
                ),
                (
                    x1,
                    max(
                        20,
                        y1 - 8
                    )
                ),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                COLOR_PERSON,
                2
            )


    for name, box in (
        result[
            "region_boxes"
        ].items()
    ):

        x1, y1, x2, y2 = box


        cv2.rectangle(
            output,
            (x1, y1),
            (x2, y2),
            COLOR_REGION,
            1
        )


        cv2.putText(
            output,
            name,
            (
                x1,
                max(
                    15,
                    y1 - 4
                )
            ),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            COLOR_REGION,
            1
        )


    return output


# ============================================================
# THUMBNAIL CREATION
# ============================================================

def make_thumbnail(
    image,
    width=150,
    height=90
):

    canvas = np.zeros(
        (
            height,
            width,
            3
        ),
        dtype=np.uint8
    )


    canvas[:] = (
        20,
        20,
        20
    )


    if (
        image is None
        or image.size == 0
    ):

        return canvas


    h, w = image.shape[:2]


    scale = min(
        width / w,
        height / h
    )


    new_w = max(
        1,
        int(
            w * scale
        )
    )

    new_h = max(
        1,
        int(
            h * scale
        )
    )


    resized = cv2.resize(
        image,
        (
            new_w,
            new_h
        )
    )


    x = (
        width - new_w
    ) // 2

    y = (
        height - new_h
    ) // 2


    canvas[
        y:y + new_h,
        x:x + new_w
    ] = resized


    return canvas


# ============================================================
# BUILD GUI
# ============================================================

def build_dashboard(
    frame,
    result,
    history,
    final_status,
    access_decision,
    fps
):

    dashboard = np.zeros(
        (
            720,
            1280,
            3
        ),
        dtype=np.uint8
    )


    dashboard[:] = COLOR_DARK


    # --------------------------------------------------------
    # Camera area
    # --------------------------------------------------------

    camera_view = (
        draw_camera_overlay(
            frame,
            result
        )
    )


    camera_view = cv2.resize(
        camera_view,
        (
            760,
            570
        )
    )


    dashboard[
        70:640,
        10:770
    ] = camera_view


    cv2.putText(
        dashboard,
        "LIVE PPE COMPLIANCE SYSTEM",
        (
            20,
            38
        ),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.85,
        COLOR_WHITE,
        2
    )


    cv2.putText(
        dashboard,
        f"FPS: {fps:.1f}",
        (
            660,
            38
        ),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        COLOR_WHITE,
        1
    )


    # --------------------------------------------------------
    # Right panel
    # --------------------------------------------------------

    panel_x = 790


    cv2.rectangle(
        dashboard,
        (
            panel_x,
            15
        ),
        (
            1270,
            705
        ),
        COLOR_PANEL,
        -1
    )


    # Current detection message

    message_color = (
        COLOR_PASS
        if result[
            "valid_person"
        ]
        else COLOR_UNCERTAIN
    )


    cv2.putText(
        dashboard,
        result[
            "message"
        ],
        (
            panel_x + 15,
            48
        ),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.63,
        message_color,
        2
    )


    # Verification count

    cv2.putText(
        dashboard,
        (
            "Verification: "
            f"{len(history)}/"
            f"{NUM_VERIFICATION_FRAMES}"
        ),
        (
            panel_x + 15,
            78
        ),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        COLOR_WHITE,
        1
    )


    # Final access state

    access_color = (
        COLOR_PASS
        if access_decision
        == "OPEN GATE"
        else COLOR_FAIL
    )


    cv2.putText(
        dashboard,
        (
            "ACCESS: "
            f"{access_decision}"
        ),
        (
            panel_x + 15,
            108
        ),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        access_color,
        2
    )


    cv2.putText(
        dashboard,
        (
            "FINAL: "
            f"{final_status}"
        ),
        (
            panel_x + 15,
            136
        ),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        status_color(
            final_status
        ),
        1
    )


    # --------------------------------------------------------
    # PPE results
    # --------------------------------------------------------

    ppe_order = [
        "Helmet",
        "Glasses",
        "Vest",
        "Left glove",
        "Right glove"
    ]


    y = 175


    for item in ppe_order:

        status = (
            result[
                "statuses"
            ].get(
                item,
                "--"
            )
        )


        confidence = (
            result[
                "confidences"
            ].get(
                item
            )
        )


        if confidence is None:

            conf_text = "--"

        else:

            conf_text = (
                f"{confidence:.3f}"
            )


        cv2.putText(
            dashboard,
            f"{item:<12}",
            (
                panel_x + 15,
                y
            ),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            COLOR_WHITE,
            1
        )


        cv2.putText(
            dashboard,
            conf_text,
            (
                panel_x + 160,
                y
            ),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            COLOR_WHITE,
            1
        )


        cv2.putText(
            dashboard,
            status,
            (
                panel_x + 245,
                y
            ),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            status_color(
                status
            ),
            2
        )


        y += 29


    # --------------------------------------------------------
    # Crop thumbnails
    # --------------------------------------------------------

    thumbnail_items = [

        (
            "HEAD",
            "Head"
        ),

        (
            "FACE",
            "Face"
        ),

        (
            "TORSO",
            "Torso"
        ),

        (
            "LEFT HAND",
            "Left hand"
        ),

        (
            "RIGHT HAND",
            "Right hand"
        )
    ]


    positions = [

        (
            panel_x + 15,
            350
        ),

        (
            panel_x + 245,
            350
        ),

        (
            panel_x + 15,
            485
        ),

        (
            panel_x + 245,
            485
        ),

        (
            panel_x + 15,
            620
        )
    ]


    for (
        label,
        crop_name
    ), (
        x,
        y
    ) in zip(
        thumbnail_items,
        positions
    ):

        cv2.putText(
            dashboard,
            label,
            (
                x,
                y - 7
            ),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            COLOR_WHITE,
            1
        )


        thumb = make_thumbnail(
            result[
                "crops"
            ].get(
                crop_name
            ),
            width=200,
            height=90
        )


        dashboard[
            y:y + 90,
            x:x + 200
        ] = thumb


        cv2.rectangle(
            dashboard,
            (
                x,
                y
            ),
            (
                x + 200,
                y + 90
            ),
            COLOR_GRAY,
            1
        )


    # --------------------------------------------------------
    # Instructions
    # --------------------------------------------------------

    cv2.putText(
        dashboard,
        (
            "Q = quit   "
            "R = reset verification   "
            "S = save screenshot"
        ),
        (
            18,
            690
        ),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        COLOR_WHITE,
        1
    )


    return dashboard


# ============================================================
# MAIN LIVE LOOP
# ============================================================

def find_camera():

    import os

    saved_camera = os.environ.get("PPE_CAMERA")

    if saved_camera:

        print("Opening saved camera:", saved_camera)

        camera = cv2.VideoCapture(
            saved_camera, cv2.CAP_V4L2
        )

        if camera.isOpened():

            for _ in range(10):
                ok, frame = camera.read()

                if ok and frame is not None:
                    return camera

        camera.release()

        raise RuntimeError(
            "Saved camera could not be opened."
        )


    from glob import glob

    print("Searching for available cameras...")

    for path in sorted(glob("/dev/video[0-9]*")):

        camera = cv2.VideoCapture(path, cv2.CAP_V4L2)

        if camera.isOpened():

            ok, frame = camera.read()

            if ok and frame is not None:

                h, w = frame.shape[:2]

                print(f"Camera found: {path}")
                print(f"Resolution: {w} x {h}")

                return camera

        camera.release()

    raise RuntimeError("No working USB camera found.")



# ============================================================
# OFFICIAL EXPERIMENTAL TESTING
# ============================================================

import csv
from pathlib import Path
from datetime import datetime
from uuid import uuid4


EXPERIMENT_DIR = Path("outputs/experiments")
EXPERIMENT_DIR.mkdir(parents=True, exist_ok=True)

TEST_ITEMS = [
    "Helmet",
    "Glasses",
    "Vest",
    "Left glove",
    "Right glove"
]

TEST_CROP_NAMES = {
    "Helmet": "Head",
    "Glasses": "Face",
    "Vest": "Torso",
    "Left glove": "Left hand",
    "Right glove": "Right hand"
}

CROP_VERSION = "tightened_0.80_0.95"
TEST_CAPTURE_COUNT = 10
TEST_CAPTURE_INTERVAL = 1.0


def append_csv(filename, row):

    path = EXPERIMENT_DIR / filename
    new_file = not path.exists() or path.stat().st_size == 0

    with path.open("a", newline="") as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(row.keys())
        )

        if new_file:
            writer.writeheader()

        writer.writerow(row)


def save_test_image(path, image):

    if image is None or image.size == 0:
        return

    if not cv2.imwrite(str(path), image):
        raise RuntimeError(f"Could not save {path}")


def save_trial_frame(
    trial,
    frame,
    result,
    latency_ms,
    fps
):

    number = len(trial["frames"]) + 1

    frame_dir = (
        trial["folder"] /
        f"frame_{number:02d}"
    )

    frame_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    save_test_image(
        frame_dir / "original.jpg",
        frame
    )

    save_test_image(
        frame_dir / "annotated.jpg",
        draw_camera_overlay(frame, result)
    )

    valid = result["valid_person"]

    statuses = {}

    for item in TEST_ITEMS:

        status = (
            result["statuses"].get(item, "UNCERTAIN")
            if valid else "UNCERTAIN"
        )

        if status not in ("PASS", "FAIL", "UNCERTAIN"):
            status = "UNCERTAIN"

        statuses[item] = status

        crop_name = TEST_CROP_NAMES[item]

        crop = result["crops"].get(crop_name)

        if valid:
            save_test_image(
                frame_dir /
                f"{crop_name.lower().replace(' ', '_')}.jpg",
                crop
            )

        actual = trial["truth"][item]

        expected = "PASS" if actual else "FAIL"

        if not valid:
            outcome = "INVALID_PERSON"

        elif status == "UNCERTAIN":
            outcome = "UNCERTAIN"

        elif status == expected:
            outcome = "CORRECT"

        elif status == "PASS":
            outcome = "FALSE_PASS"

        else:
            outcome = "FALSE_FAIL"

        append_csv(
            "frame_results.csv",
            {
                "trial_id": f"{trial['id']}_g{(number - 1) // 5 + 1}",
                "timestamp": datetime.now().isoformat(),
                "frame_number": number,
                "ppe": item,
                "actual_present": int(actual),
                "confidence": (
                    result["confidences"].get(item, "")
                    if valid else ""
                ),
                "prediction": status,
                "outcome": outcome,
                "background": trial["background"],
                "baseball_cap": int(trial["cap"]),
                "crop_version": CROP_VERSION,
                "valid_person": int(valid),
                "person_confidence": result["person_conf"],
                "pose_confidence": result["pose_conf"],
                "processing_ms": round(latency_ms, 3),
                "gui_fps": round(fps, 2)
            }
        )

    trial["frames"].append(statuses)
    trial["valid_frames"].append(valid)


def finish_trial(trial):

    final_results, final_status, access = (
        aggregate_worker(trial["frames"])
    )

    # Invalid person frames must not authorize access.

    if not all(trial["valid_frames"]):
        final_status = "UNCERTAIN"
        access = "KEEP GATE CLOSED - INVALID FRAME"

    expected_access = (
        all(trial["truth"].values())
    )

    granted = access == "OPEN GATE"

    for item in TEST_ITEMS:

        result = final_results[item]

        actual = trial["truth"][item]

        predicted = result["status"]

        expected = "PASS" if actual else "FAIL"

        if predicted == "UNCERTAIN":
            outcome = "UNCERTAIN"

        elif predicted == expected:
            outcome = "CORRECT"

        elif predicted == "PASS":
            outcome = "FALSE_PASS"

        else:
            outcome = "FALSE_FAIL"

        append_csv(
            "trial_results.csv",
            {
                "trial_id": trial["id"],
                "timestamp": datetime.now().isoformat(),
                "ppe": item,
                "actual_present": int(actual),
                "final_prediction": predicted,
                "pass_frames": result["pass_count"],
                "fail_frames": result["fail_count"],
                "uncertain_frames": result["uncertain_count"],
                "outcome": outcome,
                "background": trial["background"],
                "baseball_cap": int(trial["cap"]),
                "crop_version": CROP_VERSION,
                "valid_frames": sum(trial["valid_frames"]),
                "total_frames": len(trial["frames"]),
                "expected_access": (
                    "GRANTED" if expected_access else "DENIED"
                ),
                "actual_access": (
                    "GRANTED" if granted else "DENIED"
                ),
                "access_correct": int(
                    expected_access == granted
                )
            }
        )

    print()
    print("======================================")
    print("OFFICIAL TRIAL COMPLETE")
    print("Trial:", trial["id"])
    print("Final status:", final_status)
    print("Access:", access)
    print("Saved:", trial["folder"])

    for item in TEST_ITEMS:
        print(item, final_results[item]["status"])

    print("======================================")

    return final_status, access


# ============================================================
# MAIN LIVE GUI
# ============================================================


def finish_capture_batch(trial):

    results = []

    for start in range(0, len(trial["frames"]), 5):

        group = trial.copy()

        group["id"] = (
            f"{trial['id']}_g{start // 5 + 1}"
        )

        group["frames"] = (
            trial["frames"][start:start + 5]
        )

        group["valid_frames"] = (
            trial["valid_frames"][start:start + 5]
        )

        results.append(finish_trial(group))

    print("All 10 pictures recorded.")
    print("Both verification groups saved.")

    return "COMPLETE", "BATCH SAVED"


from gate_control import GateController


def main():

    camera = find_camera()

    camera.set(
        cv2.CAP_PROP_FRAME_WIDTH,
        CAMERA_WIDTH
    )

    camera.set(
        cv2.CAP_PROP_FRAME_HEIGHT,
        CAMERA_HEIGHT
    )

    for _ in range(20):
        camera.read()

    history = deque(
        maxlen=NUM_VERIFICATION_FRAMES
    )

    latest_result = {
        "valid_person": False,
        "message": "SEARCHING FOR PERSON",
        "person_box": None,
        "padded_box": None,
        "person_conf": None,
        "pose_conf": None,
        "region_boxes": {},
        "crops": {},
        "confidences": {},
        "statuses": {}
    }

    truth = {
        item: False
        for item in TEST_ITEMS
    }

    background = "dark"
    baseball_cap = False

    trial = None

    test_message = "MONITORING - NOT RECORDING"

    final_status = "WAITING"
    access_decision = "KEEP GATE CLOSED"

    last_sample_time = 0.0
    last_frame_time = time.perf_counter()

    fps = 0.0

    gate_controller = GateController()

    print()
    print("Live GUI started.")
    print("1-5: Set actual PPE")
    print("B: Change background label")
    print("C: Toggle baseball cap")
    print("T: Start official trial")
    print("R: Reset or cancel trial")
    print("S: Save screenshot")
    print("Q: Quit")

    try:

        while True:

            ok, frame = camera.read()

            if not ok:
                print("Camera frame read failed.")
                break

            now = time.perf_counter()

            delta = now - last_frame_time

            if delta > 0:
                fps = (
                    0.90 * fps +
                    0.10 * (1.0 / delta)
                )

            last_frame_time = now

            if now - last_sample_time >= SAMPLE_INTERVAL:

                start_time = time.perf_counter()

                latest_result = process_frame(frame)

                latency_ms = (
                    time.perf_counter() - start_time
                ) * 1000

                last_sample_time = now

                if latest_result["valid_person"]:

                    history.append(
                        latest_result["statuses"].copy()
                    )

                    if len(history) == NUM_VERIFICATION_FRAMES:

                        _, final_status, access_decision = (
                            aggregate_worker(list(history))
                        )

                    else:

                        final_status = "VERIFYING"
                        access_decision = "KEEP GATE CLOSED"

                else:

                    history.clear()
                    final_status = "WAITING"
                    access_decision = "KEEP GATE CLOSED"

                # Physical gate control
                gate_controller.update(
                    person_present=(latest_result["person_box"] is not None),
                    access=access_decision,
                    testing=(trial is not None)
                )

                # Official recording only after countdown

                if trial is not None:

                    if now >= trial.get("next_capture_time", trial["start_time"]):

                        save_trial_frame(
                            trial,
                            frame,
                            latest_result,
                            latency_ms,
                            fps
                        )

                        trial["next_capture_time"] = now + TEST_CAPTURE_INTERVAL

                        count = len(trial["frames"])

                        test_message = (
                            f"RECORDING: {count}/{TEST_CAPTURE_COUNT}"
                        )

                        if count == TEST_CAPTURE_COUNT:

                            status, access = (
                                finish_capture_batch(trial)
                            )

                            test_message = (
                                f"TRIAL SAVED: {status}"
                            )

                            trial = None

            # Countdown display

            if trial is not None:

                remaining = (
                    trial["start_time"] -
                    time.perf_counter()
                )

                if remaining > 0:

                    test_message = (
                        f"CAPTURE IN {int(remaining) + 1}"
                    )

            # Original dashboard

            dashboard = build_dashboard(
                frame,
                latest_result,
                history,
                final_status,
                access_decision,
                fps
            )

            # Additional experiment panel

            dashboard = cv2.copyMakeBorder(
                dashboard,
                0,
                180,
                0,
                0,
                cv2.BORDER_CONSTANT,
                value=(28, 28, 28)
            )

            panel_y = dashboard.shape[0] - 180

            cv2.putText(
                dashboard,
                "OFFICIAL EXPERIMENT MODE",
                (20, panel_y + 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (240, 240, 240),
                2
            )

            truth_text = " | ".join(
                f"{i + 1}. {item}: "
                f"{'YES' if truth[item] else 'NO'}"
                for i, item in enumerate(TEST_ITEMS)
            )

            cv2.putText(
                dashboard,
                truth_text,
                (20, panel_y + 55),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.50,
                (220, 220, 220),
                1
            )

            cv2.putText(
                dashboard,
                f"Background: {background} | "
                f"Baseball cap: {'YES' if baseball_cap else 'NO'}",
                (20, panel_y + 82),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.50,
                (220, 220, 220),
                1
            )

            cv2.putText(
                dashboard,
                test_message,
                (20, panel_y + 112),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (
                    (0, 220, 255)
                    if trial is not None
                    else (80, 220, 120)
                ),
                2
            )

            cv2.putText(
                dashboard,
                "T: Trial | 1-5: Actual PPE | B: Background | C: Cap",
                (20, panel_y + 137),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (220, 220, 220),
                1
            )

            cv2.putText(
                dashboard,
                "HARDWARE: " + gate_controller.message,
                (20, panel_y + 165),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 220, 255),
                2
            )

            cv2.imshow(
                "PPE Compliance Live GUI",
                dashboard
            )

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break

            elif key == ord("r"):

                if trial is not None:
                    print(
                        "Trial cancelled:",
                        trial["id"]
                    )

                trial = None
                history.clear()

                final_status = "WAITING"
                access_decision = "KEEP GATE CLOSED"

                test_message = "MONITORING - NOT RECORDING"

            elif key == ord("s"):

                name = (
                    "outputs/live_gui_" +
                    datetime.now().strftime(
                        "%Y%m%d_%H%M%S_%f"
                    ) +
                    ".jpg"
                )

                cv2.imwrite(name, dashboard)

                print("Saved:", name)

            # Labels are locked during an official trial.

            elif trial is None:

                if ord("1") <= key <= ord("5"):

                    item = TEST_ITEMS[key - ord("1")]

                    truth[item] = not truth[item]

                    print(item, truth[item])

                elif key == ord("b"):

                    background = (
                        "bright"
                        if background == "dark"
                        else "dark"
                    )

                    print("Background:", background)

                elif key == ord("c"):

                    baseball_cap = not baseball_cap

                    print(
                        "Baseball cap:",
                        baseball_cap
                    )

                elif key == ord("t"):

                    if baseball_cap and truth["Helmet"]:

                        test_message = (
                            "CHECK LABELS: CAP AND HELMET"
                        )

                        continue

                    trial_id = (
                        datetime.now().strftime(
                            "%Y%m%d_%H%M%S"
                        ) +
                        "_" +
                        uuid4().hex[:6]
                    )

                    folder = (
                        EXPERIMENT_DIR /
                        f"trial_{trial_id}"
                    )

                    folder.mkdir()

                    trial = {
                        "id": trial_id,
                        "folder": folder,
                        "truth": truth.copy(),
                        "background": background,
                        "cap": baseball_cap,
                        "start_time": (
                            time.perf_counter() + 3.0
                        ),
                        "frames": [],
                        "valid_frames": []
                    }

                    history.clear()

                    final_status = "WAITING"
                    access_decision = "KEEP GATE CLOSED"

                    test_message = "CAPTURE IN 3"

                    print()
                    print("Starting trial:", trial_id)
                    print("Ground truth:", truth)
                    print("Background:", background)
                    print("Baseball cap:", baseball_cap)

    finally:

        gate_controller.close()
        camera.release()
        cv2.destroyAllWindows()

        print("Live GUI closed.")


if __name__ == "__main__":

    main()
