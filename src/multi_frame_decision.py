# ============================================================
# MULTI-FRAME PPE VERIFICATION
#
# Final access rule:
#
# - Collect 5 frames.
# - Each PPE item must PASS in at least 4 frames.
# - If an item FAILS in at least 2 frames, final status = FAIL.
# - Otherwise final status = UNCERTAIN.
#
# Gate opens ONLY when every PPE item receives final PASS.
# ============================================================


NUM_FRAMES = 5

PASS_REQUIRED = 4

FAIL_REQUIRED = 2


PPE_ITEMS = [
    "Helmet",
    "Glasses",
    "Vest",
    "Left glove",
    "Right glove"
]


# ============================================================
# AGGREGATE ONE PPE ITEM
# ============================================================

def aggregate_item(statuses):

    pass_count = statuses.count(
        "PASS"
    )

    fail_count = statuses.count(
        "FAIL"
    )

    uncertain_count = statuses.count(
        "UNCERTAIN"
    )


    if pass_count >= PASS_REQUIRED:

        final_status = "PASS"


    elif fail_count >= FAIL_REQUIRED:

        final_status = "FAIL"


    else:

        final_status = "UNCERTAIN"


    return {
        "status": final_status,
        "pass_count": pass_count,
        "fail_count": fail_count,
        "uncertain_count": uncertain_count
    }


# ============================================================
# AGGREGATE COMPLETE WORKER
#
# frame_results example:
#
# [
#     {
#         "Helmet": "PASS",
#         "Glasses": "PASS",
#         ...
#     },
#     ...
# ]
# ============================================================

def aggregate_worker(
    frame_results
):

    if len(frame_results) != NUM_FRAMES:

        raise ValueError(
            f"Expected {NUM_FRAMES} frames, "
            f"received {len(frame_results)}."
        )


    final_results = {}


    for item in PPE_ITEMS:

        statuses = [

            frame[item]

            for frame in frame_results
        ]


        final_results[item] = (
            aggregate_item(
                statuses
            )
        )


    # --------------------------------------------------------
    # Final access-control decision
    # --------------------------------------------------------

    statuses = [

        result["status"]

        for result in final_results.values()
    ]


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

        access_decision = (
            "KEEP GATE CLOSED - RETRY"
        )


    return (
        final_results,
        overall_status,
        access_decision
    )


# ============================================================
# DISPLAY FUNCTION
# ============================================================

def print_multi_frame_results(
    final_results,
    overall_status,
    access_decision
):

    print()

    print(
        "========== MULTI-FRAME PPE RESULT =========="
    )

    print()


    for item in PPE_ITEMS:

        result = final_results[
            item
        ]

        print(
            f"{item:12s} "
            f"{result['status']:9s} "
            f"| PASS={result['pass_count']} "
            f"FAIL={result['fail_count']} "
            f"UNCERTAIN={result['uncertain_count']}"
        )


    print()

    print(
        "--------------------------------------------"
    )

    print(
        "OVERALL PPE STATUS:",
        overall_status
    )

    print(
        "ACCESS DECISION:",
        access_decision
    )

    print(
        "============================================"
    )


# ============================================================
# SIMPLE SELF-TEST
# ============================================================

if __name__ == "__main__":

    # Example worker:
    #
    # Helmet, glasses and vest fail repeatedly.
    # Gloves are uncertain.
    #
    # This should keep the gate closed.

    example_frames = [

        {
            "Helmet": "FAIL",
            "Glasses": "FAIL",
            "Vest": "FAIL",
            "Left glove": "UNCERTAIN",
            "Right glove": "UNCERTAIN"
        },

        {
            "Helmet": "FAIL",
            "Glasses": "FAIL",
            "Vest": "FAIL",
            "Left glove": "FAIL",
            "Right glove": "UNCERTAIN"
        },

        {
            "Helmet": "FAIL",
            "Glasses": "FAIL",
            "Vest": "FAIL",
            "Left glove": "UNCERTAIN",
            "Right glove": "FAIL"
        },

        {
            "Helmet": "FAIL",
            "Glasses": "FAIL",
            "Vest": "FAIL",
            "Left glove": "UNCERTAIN",
            "Right glove": "UNCERTAIN"
        },

        {
            "Helmet": "FAIL",
            "Glasses": "FAIL",
            "Vest": "FAIL",
            "Left glove": "UNCERTAIN",
            "Right glove": "UNCERTAIN"
        }
    ]


    final_results, overall_status, access_decision = (
        aggregate_worker(
            example_frames
        )
    )


    print_multi_frame_results(
        final_results,
        overall_status,
        access_decision
    )
