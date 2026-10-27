import torch
import torch.nn as nn

from torchvision import datasets, transforms
from torch.utils.data import DataLoader


# ============================================================
# SETTINGS
# ============================================================

VAL_DIR = "data/processed/gloves/val"
MODEL_PATH = "models/glove_cnn_v2.pth"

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

print(
    "Using device:",
    device
)


# ============================================================
# CUSTOM GLOVE CNN V2
# ============================================================

class GloveCNNv2(nn.Module):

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


# Expected ImageFolder order:
# ['glove', 'no_glove']

glove_class = dataset.class_to_idx[
    "glove"
]

no_glove_class = dataset.class_to_idx[
    "no_glove"
]


# ============================================================
# LOAD MODEL
# ============================================================

model = GloveCNNv2().to(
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
# COLLECT GLOVE CONFIDENCES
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

        glove_probabilities = probabilities[
            :,
            glove_class
        ]

        confidences.extend(
            glove_probabilities
            .cpu()
            .tolist()
        )

        labels_all.extend(
            labels.tolist()
        )


# ============================================================
# COUNTS
# ============================================================

glove_total = sum(
    label == glove_class
    for label in labels_all
)

no_glove_total = sum(
    label == no_glove_class
    for label in labels_all
)


print()

print(
    "Glove samples:",
    glove_total
)

print(
    "No-glove samples:",
    no_glove_total
)


# ============================================================
# PASS THRESHOLD CALIBRATION
#
# False PASS =
# actual bare hand classified as wearing glove
# ============================================================

print()

print(
    "=" * 95
)

print(
    "GLOVE CNN V2 PASS THRESHOLD CALIBRATION"
)

print(
    "=" * 95
)


print(
    f"{'PASS Thr':>9}"
    f"{'True Glove PASS':>19}"
    f"{'Glove Pass %':>16}"
    f"{'False PASS':>14}"
    f"{'False Pass %':>16}"
    f"{'Uncertain':>13}"
)


print(
    "-" * 95
)


for pass_threshold in PASS_THRESHOLDS:

    true_glove_pass = 0
    false_pass = 0
    uncertain = 0


    for confidence, label in zip(
        confidences,
        labels_all
    ):

        # PASS
        if confidence >= pass_threshold:

            if label == glove_class:

                true_glove_pass += 1

            else:

                false_pass += 1


        # UNCERTAIN
        elif confidence > FAIL_THRESHOLD:

            uncertain += 1


    glove_pass_rate = (
        100.0
        * true_glove_pass
        / glove_total
    )


    false_pass_rate = (
        100.0
        * false_pass
        / no_glove_total
    )


    print(
        f"{pass_threshold:>9.2f}"
        f"{true_glove_pass:>19}"
        f"{glove_pass_rate:>15.2f}%"
        f"{false_pass:>14}"
        f"{false_pass_rate:>15.2f}%"
        f"{uncertain:>13}"
    )


# ============================================================
# CONFIDENCE EXTREMES
# ============================================================

no_glove_confidences = [

    confidence

    for confidence, label in zip(
        confidences,
        labels_all
    )

    if label == no_glove_class
]


glove_confidences = [

    confidence

    for confidence, label in zip(
        confidences,
        labels_all
    )

    if label == glove_class
]


print()
print("=" * 95)

print(
    "Highest glove confidence from an actual NO-GLOVE image:"
)

print(
    f"{max(no_glove_confidences):.4f}"
)

print()

print(
    "Lowest glove confidence from an actual GLOVE image:"
)

print(
    f"{min(glove_confidences):.4f}"
)

