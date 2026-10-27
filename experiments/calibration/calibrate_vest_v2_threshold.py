import torch
import torch.nn as nn

from torchvision import datasets, transforms
from torch.utils.data import DataLoader


# ============================================================
# SETTINGS
# ============================================================

VAL_DIR = "data/processed/vest/val"
MODEL_PATH = "models/vest_cnn_v2.pth"

FAIL_THRESHOLD = 0.30

PASS_THRESHOLDS = [
    0.50,
    0.60,
    0.70,
    0.75,
    0.80,
    0.85,
    0.90,
    0.95,
    0.97,
    0.99
]


# ============================================================
# DEVICE
# ============================================================

device = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

print("Using device:", device)


# ============================================================
# CUSTOM VEST CNN V2
# ============================================================

class VestCNNv2(nn.Module):

    def __init__(self):

        super().__init__()

        self.features = nn.Sequential(

            nn.Conv2d(3, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),

            nn.Conv2d(32, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),

            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),

            nn.Conv2d(64, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),

            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),

            nn.Conv2d(128, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),

            nn.MaxPool2d(2),

            nn.Conv2d(128, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),

            nn.Conv2d(256, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),

            nn.MaxPool2d(2),

            nn.AdaptiveAvgPool2d((1, 1))
        )

        self.classifier = nn.Sequential(

            nn.Flatten(),

            nn.Dropout(0.40),

            nn.Linear(256, 128),

            nn.ReLU(),

            nn.Dropout(0.30),

            nn.Linear(128, 2)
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
# DATASET
# ============================================================

dataset = datasets.ImageFolder(
    VAL_DIR,
    transform=transform
)

loader = DataLoader(
    dataset,
    batch_size=32,
    shuffle=False,
    num_workers=0
)


print(
    "Classes:",
    dataset.classes
)

print(
    "Validation images:",
    len(dataset)
)


# ImageFolder order:
# ['no_vest', 'vest']

vest_class = dataset.class_to_idx[
    "vest"
]

no_vest_class = dataset.class_to_idx[
    "no_vest"
]


# ============================================================
# LOAD MODEL
# ============================================================

model = VestCNNv2().to(
    device
)

model.load_state_dict(

    torch.load(
        MODEL_PATH,
        map_location=device,
        weights_only=True
    )
)

model.eval()


# ============================================================
# COLLECT VEST CONFIDENCES
# ============================================================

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

        vest_probabilities = probabilities[
            :,
            vest_class
        ]

        confidences.extend(
            vest_probabilities
            .cpu()
            .tolist()
        )

        labels_all.extend(
            labels.tolist()
        )


# ============================================================
# COUNTS
# ============================================================

vest_total = sum(
    label == vest_class
    for label in labels_all
)

no_vest_total = sum(
    label == no_vest_class
    for label in labels_all
)


print()

print(
    "Vest samples:",
    vest_total
)

print(
    "No-vest samples:",
    no_vest_total
)


# ============================================================
# THRESHOLD CALIBRATION
#
# False PASS =
# actual no-vest worker predicted as wearing a vest
# ============================================================

print()

print(
    "=" * 95
)

print(
    "VEST CNN V2 PASS THRESHOLD CALIBRATION"
)

print(
    "=" * 95
)


print(
    f"{'PASS Thr':>9}"
    f"{'True Vest PASS':>18}"
    f"{'Vest Pass %':>16}"
    f"{'False PASS':>14}"
    f"{'False Pass %':>16}"
    f"{'Uncertain':>13}"
)

print(
    "-" * 95
)


for pass_threshold in PASS_THRESHOLDS:

    true_vest_pass = 0
    false_pass = 0
    uncertain = 0


    for confidence, label in zip(
        confidences,
        labels_all
    ):

        if confidence >= pass_threshold:

            if label == vest_class:

                true_vest_pass += 1

            else:

                false_pass += 1


        elif confidence > FAIL_THRESHOLD:

            uncertain += 1


    vest_pass_rate = (
        100.0
        * true_vest_pass
        / vest_total
    )


    false_pass_rate = (
        100.0
        * false_pass
        / no_vest_total
    )


    print(
        f"{pass_threshold:>9.2f}"
        f"{true_vest_pass:>18}"
        f"{vest_pass_rate:>15.2f}%"
        f"{false_pass:>14}"
        f"{false_pass_rate:>15.2f}%"
        f"{uncertain:>13}"
    )


# ============================================================
# CONFIDENCE EXTREMES
# ============================================================

no_vest_confidences = [

    confidence

    for confidence, label in zip(
        confidences,
        labels_all
    )

    if label == no_vest_class
]


vest_confidences = [

    confidence

    for confidence, label in zip(
        confidences,
        labels_all
    )

    if label == vest_class
]


print()
print("=" * 95)

print(
    "Highest vest confidence from an actual NO-VEST image:"
)

print(
    f"{max(no_vest_confidences):.4f}"
)

print()

print(
    "Lowest vest confidence from an actual VEST image:"
)

print(
    f"{min(vest_confidences):.4f}"
)

print("=" * 95)
