from region_extraction import (
    crop_person,
    extract_regions
)

from predict_ppe import (
    helmet_model,
    glasses_model,
    vest_model,
    glove_model,
    predict,
    decision
)


# ============================================================
# REGION PATHS
# ============================================================

HEAD_PATH = "outputs/regions/head.jpg"
FACE_PATH = "outputs/regions/face.jpg"
TORSO_PATH = "outputs/regions/torso.jpg"
LEFT_HAND_PATH = "outputs/regions/left_hand.jpg"
RIGHT_HAND_PATH = "outputs/regions/right_hand.jpg"


# ============================================================
# COMPLETE SINGLE-FRAME PPE CHECK
# ============================================================

def main():

    print()
    print(
        "======================================"
    )

    print(
        "RUNNING COMPLETE PPE PIPELINE"
    )

    print(
        "======================================"
    )


    # --------------------------------------------------------
    # Stage 1:
    # YOLO person detection + padded crop
    # --------------------------------------------------------

    crop_person()


    # --------------------------------------------------------
    # Stage 2:
    # Pose-based PPE region extraction
    # --------------------------------------------------------

    extract_regions()


    # --------------------------------------------------------
    # Stage 3:
    # Custom CNN V2 classification
    # --------------------------------------------------------

    helmet_conf = predict(
        helmet_model,
        HEAD_PATH,
        positive_class=0
    )

    glasses_conf = predict(
        glasses_model,
        FACE_PATH,
        positive_class=0
    )

    vest_conf = predict(
        vest_model,
        TORSO_PATH,
        positive_class=1
    )

    left_glove_conf = predict(
        glove_model,
        LEFT_HAND_PATH,
        positive_class=0
    )

    right_glove_conf = predict(
        glove_model,
        RIGHT_HAND_PATH,
        positive_class=0
    )


    # --------------------------------------------------------
    # Three-state decisions
    # --------------------------------------------------------

    helmet_status = decision(
        helmet_conf,
        "helmet"
    )

    glasses_status = decision(
        glasses_conf,
        "glasses"
    )

    vest_status = decision(
        vest_conf,
        "vest"
    )

    left_glove_status = decision(
        left_glove_conf,
        "glove"
    )

    right_glove_status = decision(
        right_glove_conf,
        "glove"
    )


    # --------------------------------------------------------
    # Display results
    # --------------------------------------------------------

    print()

    print(
        "========== WORKER PPE CHECK =========="
    )

    print()

    print(
        f"Helmet:      "
        f"{helmet_conf:.3f}  "
        f"{helmet_status}"
    )

    print(
        f"Glasses:     "
        f"{glasses_conf:.3f}  "
        f"{glasses_status}"
    )

    print(
        f"Vest:        "
        f"{vest_conf:.3f}  "
        f"{vest_status}"
    )

    print(
        f"Left glove:  "
        f"{left_glove_conf:.3f}  "
        f"{left_glove_status}"
    )

    print(
        f"Right glove: "
        f"{right_glove_conf:.3f}  "
        f"{right_glove_status}"
    )


    # --------------------------------------------------------
    # Worker-level fusion
    # --------------------------------------------------------

    results = {
        "Helmet": helmet_status,
        "Glasses": glasses_status,
        "Vest": vest_status,
        "Left glove": left_glove_status,
        "Right glove": right_glove_status
    }


    statuses = list(
        results.values()
    )


    if all(
        status == "PASS"
        for status in statuses
    ):

        overall_status = "PASS"
        access_decision = "OPEN GATE"


    elif any(
        status == "FAIL"
        for status in statuses
    ):

        overall_status = "FAIL"
        access_decision = "KEEP GATE CLOSED"


    else:

        overall_status = "UNCERTAIN"
        access_decision = "TAKE ANOTHER FRAME"


    print()

    print(
        "--------------------------------------"
    )

    print(
        "OVERALL PPE STATUS:",
        overall_status
    )

    print(
        "ACCESS DECISION:",
        access_decision
    )


    # --------------------------------------------------------
    # Non-pass items
    # --------------------------------------------------------

    attention_items = {

        item: status

        for item, status
        in results.items()

        if status != "PASS"
    }


    if attention_items:

        print()

        print(
            "Items needing attention:"
        )


        for item, status in attention_items.items():

            print(
                f"- {item}: {status}"
            )


    print()

    print(
        "======================================"
    )


if __name__ == "__main__":

    main()
