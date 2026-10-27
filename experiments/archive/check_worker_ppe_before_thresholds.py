from predict_ppe import (
    helmet_model,
    glasses_model,
    vest_model,
    glove_model,
    predict,
    decision
)


# --------------------------------------------------
# Region image paths
# --------------------------------------------------

HEAD_IMAGE = "outputs/regions/head.jpg"
FACE_IMAGE = "outputs/regions/face.jpg"
TORSO_IMAGE = "outputs/regions/torso.jpg"

LEFT_HAND_IMAGE = "outputs/regions/left_hand.jpg"
RIGHT_HAND_IMAGE = "outputs/regions/right_hand.jpg"


# --------------------------------------------------
# Run PPE classifiers
# --------------------------------------------------

helmet_conf = predict(
    helmet_model,
    HEAD_IMAGE,
    positive_class=0
)

glasses_conf = predict(
    glasses_model,
    FACE_IMAGE,
    positive_class=0
)

vest_conf = predict(
    vest_model,
    TORSO_IMAGE,
    positive_class=1
)

left_glove_conf = predict(
    glove_model,
    LEFT_HAND_IMAGE,
    positive_class=0
)

right_glove_conf = predict(
    glove_model,
    RIGHT_HAND_IMAGE,
    positive_class=0
)


# --------------------------------------------------
# Convert confidence scores to decisions
# --------------------------------------------------

helmet_status = decision(
    helmet_conf
)

glasses_status = decision(
    glasses_conf
)

vest_status = decision(
    vest_conf
)

left_glove_status = decision(
    left_glove_conf
)

right_glove_status = decision(
    right_glove_conf
)


# --------------------------------------------------
# Print individual PPE results
# --------------------------------------------------

print()
print("========== WORKER PPE CHECK ==========")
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


# --------------------------------------------------
# Worker-level decision
# --------------------------------------------------

statuses = [
    helmet_status,
    glasses_status,
    vest_status,
    left_glove_status,
    right_glove_status
]


print()
print("--------------------------------------")


if all(
    status == "PASS"
    for status in statuses
):

    overall_status = "PASS"

    print(
        "OVERALL PPE STATUS: PASS"
    )

    print(
        "ACCESS DECISION: OPEN GATE"
    )


elif any(
    status == "FAIL"
    for status in statuses
):

    overall_status = "FAIL"

    print(
        "OVERALL PPE STATUS: FAIL"
    )

    print(
        "ACCESS DECISION: KEEP GATE CLOSED"
    )


else:

    overall_status = "UNCERTAIN"

    print(
        "OVERALL PPE STATUS: UNCERTAIN"
    )

    print(
        "ACCESS DECISION: TAKE ANOTHER FRAME"
    )


# --------------------------------------------------
# Show which PPE items need attention
# --------------------------------------------------

ppe_results = {
    "Helmet": helmet_status,
    "Glasses": glasses_status,
    "Vest": vest_status,
    "Left glove": left_glove_status,
    "Right glove": right_glove_status
}


problem_items = [

    name

    for name, status in ppe_results.items()

    if status != "PASS"
]


if problem_items:

    print()
    print(
        "Items needing attention:"
    )

    for item in problem_items:

        print(
            f"- {item}: "
            f"{ppe_results[item]}"
        )


print()
print("======================================")
