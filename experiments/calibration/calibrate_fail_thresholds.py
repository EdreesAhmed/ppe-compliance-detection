import torch
import torch.nn as nn

from torchvision import datasets, transforms
from torch.utils.data import DataLoader


# ============================================================
# SETTINGS
# ============================================================

FAIL_THRESHOLDS = [
    0.01,
    0.03,
    0.05,
    0.10,
    0.15,
    0.20,
    0.25,
    0.30,
    0.35,
    0.40,
    0.50
]


PPE_CONFIG = {

    "helmet": {
        "val_dir": "data/processed/helmet/val",
        "model_path": "models/helmet_cnn_v2.pth",
        "positive_name": "helmet",
        "negative_name": "no_helmet",
        "pass_threshold": 0.80
    },

    "glasses": {
        "val_dir": "data/processed/glasses/val",
        "model_path": "models/glasses_cnn_v2.pth",
        "positive_name": "glasses",
        "negative_name": "no_glasses",
        "pass_threshold": 0.75
    },

    "vest": {
        "val_dir": "data/processed/vest/val",
        "model_path": "models/vest_cnn_v2.pth",
        "positive_name": "vest",
        "negative_name": "no_vest",
        "pass_threshold": 0.90
    },

    "glove": {
        "val_dir": "data/processed/gloves/val",
        "model_path": "models/glove_cnn_v2.pth",
        "positive_name": "glove",
        "negative_name": "no_glove",
        "pass_threshold": 0.90
    }
}


# ============================================================
# DEVICE
# ============================================================

device = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

print(
    "Using device:",
    device
)


# ============================================================
# CUSTOM CNN V2
# ============================================================

class CustomCNNv2(nn.Module):

    def __init__(self):

        super().__init__()

        self.features = nn.Sequential(

            # Block 1
            nn.Conv2d(
                3,
                32,
                kernel_size=3,
                padding=1
            ),

            nn.BatchNorm2d(32),
            nn.ReLU(),

            nn.Conv2d(
                32,
                32,
                kernel_size=3,
                padding=1
            ),

            nn.BatchNorm2d(32),
            nn.ReLU(),

            nn.MaxPool2d(2),


            # Block 2
            nn.Conv2d(
                32,
                64,
                kernel_size=3,
                padding=1
            ),

            nn.BatchNorm2d(64),
            nn.ReLU(),

            nn.Conv2d(
                64,
                64,
                kernel_size=3,
                padding=1
            ),

            nn.BatchNorm2d(64),
            nn.ReLU(),

            nn.MaxPool2d(2),


            # Block 3
            nn.Conv2d(
                64,
                128,
                kernel_size=3,
                padding=1
            ),

            nn.BatchNorm2d(128),
            nn.ReLU(),

            nn.Conv2d(
                128,
                128,
                kernel_size=3,
                padding=1
            ),

            nn.BatchNorm2d(128),
            nn.ReLU(),

            nn.MaxPool2d(2),


            # Block 4
            nn.Conv2d(
                128,
                256,
                kernel_size=3,
                padding=1
            ),

            nn.BatchNorm2d(256),
            nn.ReLU(),

            nn.Conv2d(
                256,
                256,
                kernel_size=3,
                padding=1
            ),

            nn.BatchNorm2d(256),
            nn.ReLU(),

            nn.MaxPool2d(2),


            nn.AdaptiveAvgPool2d(
                (1, 1)
            )
        )


        self.classifier = nn.Sequential(

            nn.Flatten(),

            nn.Dropout(
                0.40
            ),

            nn.Linear(
                256,
                128
            ),

            nn.ReLU(),

            nn.Dropout(
                0.30
            ),

            nn.Linear(
                128,
                2
            )
        )


    def forward(self, x):

        x = self.features(x)

        return self.classifier(x)


# ============================================================
# VALIDATION TRANSFORM
# ============================================================

transform = transforms.Compose([

    transforms.Resize(
        (224, 224)
    ),

    transforms.ToTensor()
])


# ============================================================
# CALIBRATION FUNCTION
# ============================================================

def calibrate_ppe(
    ppe_name,
    config
):

    print()
    print()
    print(
        "=" * 100
    )

    print(
        f"{ppe_name.upper()} CNN V2 "
        f"FAIL THRESHOLD CALIBRATION"
    )

    print(
        "=" * 100
    )


    # --------------------------------------------------------
    # Dataset
    # --------------------------------------------------------

    dataset = datasets.ImageFolder(
        config["val_dir"],
        transform=transform
    )

    loader = DataLoader(
        dataset,
        batch_size=32,
        shuffle=False,
        num_workers=0
    )


    positive_class = dataset.class_to_idx[
        config["positive_name"]
    ]

    negative_class = dataset.class_to_idx[
        config["negative_name"]
    ]


    print(
        "Classes:",
        dataset.classes
    )

    print(
        "Validation images:",
        len(dataset)
    )

    print(
        "PASS threshold:",
        config["pass_threshold"]
    )


    # --------------------------------------------------------
    # Load model
    # --------------------------------------------------------

    model = CustomCNNv2().to(
        device
    )

    model.load_state_dict(

        torch.load(
            config["model_path"],
            map_location=device,
            weights_only=True
        )
    )

    model.eval()


    # --------------------------------------------------------
    # Collect positive-PPE confidences
    # --------------------------------------------------------

    confidences = []
    labels_all = []


    with torch.no_grad():

        for images, labels in loader:

            images = images.to(
                device
            )

            outputs = model(
                images
            )

            probabilities = torch.softmax(
                outputs,
                dim=1
            )

            positive_confidence = probabilities[
                :,
                positive_class
            ]

            confidences.extend(
                positive_confidence
                .cpu()
                .tolist()
            )

            labels_all.extend(
                labels.tolist()
            )


    positive_total = sum(
        label == positive_class
        for label in labels_all
    )

    negative_total = sum(
        label == negative_class
        for label in labels_all
    )


    print()

    print(
        "Positive PPE samples:",
        positive_total
    )

    print(
        "Missing PPE samples:",
        negative_total
    )


    # --------------------------------------------------------
    # Threshold table
    #
    # True FAIL:
    # actual missing PPE correctly receives FAIL.
    #
    # False FAIL:
    # actual PPE wearer incorrectly receives FAIL.
    # --------------------------------------------------------

    print()

    print(
        f"{'FAIL Thr':>9}"
        f"{'True FAIL':>13}"
        f"{'Missing PPE FAIL %':>21}"
        f"{'False FAIL':>14}"
        f"{'PPE False FAIL %':>19}"
        f"{'Uncertain':>13}"
    )

    print(
        "-" * 100
    )


    pass_threshold = config[
        "pass_threshold"
    ]


    for fail_threshold in FAIL_THRESHOLDS:

        true_fail = 0
        false_fail = 0
        uncertain = 0


        for confidence, label in zip(
            confidences,
            labels_all
        ):

            # --------------------------------------------
            # FAIL region
            # --------------------------------------------

            if confidence <= fail_threshold:

                if label == negative_class:

                    true_fail += 1

                else:

                    false_fail += 1


            # --------------------------------------------
            # UNCERTAIN region
            # --------------------------------------------

            elif confidence < pass_threshold:

                uncertain += 1


        true_fail_rate = (
            100.0
            * true_fail
            / negative_total
        )


        false_fail_rate = (
            100.0
            * false_fail
            / positive_total
        )


        print(
            f"{fail_threshold:>9.2f}"
            f"{true_fail:>13}"
            f"{true_fail_rate:>20.2f}%"
            f"{false_fail:>14}"
            f"{false_fail_rate:>18.2f}%"
            f"{uncertain:>13}"
        )


    # --------------------------------------------------------
    # Useful extremes
    # --------------------------------------------------------

    positive_confidences = [

        confidence

        for confidence, label in zip(
            confidences,
            labels_all
        )

        if label == positive_class
    ]


    negative_confidences = [

        confidence

        for confidence, label in zip(
            confidences,
            labels_all
        )

        if label == negative_class
    ]


    print()

    print(
        "Lowest PPE confidence from an "
        "actual PPE-positive image:"
    )

    print(
        f"{min(positive_confidences):.4f}"
    )


    print()

    print(
        "Highest PPE confidence from an "
        "actual missing-PPE image:"
    )

    print(
        f"{max(negative_confidences):.4f}"
    )


# ============================================================
# RUN ALL FOUR
# ============================================================

for ppe_name, config in PPE_CONFIG.items():

    calibrate_ppe(
        ppe_name,
        config
    )


print()
print()

print(
    "=" * 100
)

print(
    "FAIL THRESHOLD CALIBRATION COMPLETE"
)

print(
    "=" * 100
)
