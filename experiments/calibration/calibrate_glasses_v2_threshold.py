import torch
import torch.nn as nn

from torchvision import datasets, transforms
from torch.utils.data import DataLoader


# ============================================================
# SETTINGS
# ============================================================

VAL_DIR = "data/processed/glasses/val"
MODEL_PATH = "models/glasses_cnn_v2.pth"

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
# CUSTOM CNN V2
# ============================================================

class GlassesCNNv2(nn.Module):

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


glasses_class = dataset.class_to_idx[
    "glasses"
]

no_glasses_class = dataset.class_to_idx[
    "no_glasses"
]


# ============================================================
# LOAD MODEL
# ============================================================

model = GlassesCNNv2().to(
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
# COLLECT GLASSES CONFIDENCE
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

        glasses_probabilities = probabilities[
            :,
            glasses_class
        ]

        confidences.extend(
            glasses_probabilities
            .cpu()
            .tolist()
        )

        labels_all.extend(
            labels.tolist()
        )


# ============================================================
# COUNTS
# ============================================================

glasses_total = sum(
    label == glasses_class
    for label in labels_all
)

no_glasses_total = sum(
    label == no_glasses_class
    for label in labels_all
)


print()

print(
    "Glasses samples:",
    glasses_total
)

print(
    "No-glasses samples:",
    no_glasses_total
)


# ============================================================
# THRESHOLD TABLE
#
# False PASS =
# actual no-glasses worker accepted as wearing glasses
# ============================================================

print()

print(
    "=" * 95
)

print(
    "GLASSES CNN V2 PASS THRESHOLD CALIBRATION"
)

print(
    "=" * 95
)


print(
    f"{'PASS Thr':>9}"
    f"{'True Glasses PASS':>20}"
    f"{'Glasses Pass %':>17}"
    f"{'False PASS':>14}"
    f"{'False Pass %':>16}"
    f"{'Uncertain':>13}"
)


print(
    "-" * 95
)


for pass_threshold in PASS_THRESHOLDS:

    true_glasses_pass = 0
    false_pass = 0
    uncertain = 0


    for confidence, label in zip(
        confidences,
        labels_all
    ):

        if confidence >= pass_threshold:

            if label == glasses_class:

                true_glasses_pass += 1

            else:

                false_pass += 1


        elif confidence > FAIL_THRESHOLD:

            uncertain += 1


    glasses_pass_rate = (
        100.0
        * true_glasses_pass
        / glasses_total
    )


    false_pass_rate = (
        100.0
        * false_pass
        / no_glasses_total
    )


    print(
        f"{pass_threshold:>9.2f}"
        f"{true_glasses_pass:>20}"
        f"{glasses_pass_rate:>16.2f}%"
        f"{false_pass:>14}"
        f"{false_pass_rate:>15.2f}%"
        f"{uncertain:>13}"
    )


# ============================================================
# CONFIDENCE EXTREMES
# ============================================================

no_glasses_confidences = [

    confidence

    for confidence, label in zip(
        confidences,
        labels_all
    )

    if label == no_glasses_class
]


glasses_confidences = [

    confidence

    for confidence, label in zip(
        confidences,
        labels_all
    )

    if label == glasses_class
]


print()
print("=" * 95)

print(
    "Highest glasses confidence from an actual NO-GLASSES image:"
)

print(
    f"{max(no_glasses_confidences):.4f}"
)

print()

print(
    "Lowest glasses confidence from an actual GLASSES image:"
)

print(
    f"{min(glasses_confidences):.4f}"
)

print("=" * 95)
