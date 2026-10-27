import os
import time

import torch
import torch.nn as nn

from torchvision import datasets, transforms
from torch.utils.data import DataLoader

import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)


# ============================================================
# PATHS
# ============================================================

TEST_DIR = "data/processed/helmet/test"

MODEL_PATH = "models/helmet_cnn_v2.pth"

METRICS_DIR = "outputs/metrics"

CM_PATH = os.path.join(
    METRICS_DIR,
    "helmet_cnn_v2_confusion_matrix.png"
)

RESULTS_PATH = os.path.join(
    METRICS_DIR,
    "helmet_cnn_v2_results.txt"
)

os.makedirs(
    METRICS_DIR,
    exist_ok=True
)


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
# TEST TRANSFORM
# ============================================================

test_transform = transforms.Compose([

    transforms.Resize(
        (224, 224)
    ),

    transforms.ToTensor()
])


# ============================================================
# DATASET
# ============================================================

test_dataset = datasets.ImageFolder(
    TEST_DIR,
    transform=test_transform
)

print(
    "Classes:",
    test_dataset.classes
)

print(
    "Test images:",
    len(test_dataset)
)


test_loader = DataLoader(
    test_dataset,
    batch_size=1,
    shuffle=False,
    num_workers=0
)


# ============================================================
# CUSTOM CNN V2
# Must match training architecture exactly
# ============================================================

class HelmetCNNv2(nn.Module):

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

        x = self.classifier(x)

        return x


# ============================================================
# LOAD MODEL
# ============================================================

model = HelmetCNNv2().to(
    device
)

state_dict = torch.load(
    MODEL_PATH,
    map_location=device,
    weights_only=True
)

model.load_state_dict(
    state_dict
)

model.eval()


# ============================================================
# CLASS INDEX
# ============================================================

helmet_class = test_dataset.class_to_idx[
    "helmet"
]

no_helmet_class = test_dataset.class_to_idx[
    "no_helmet"
]


# ============================================================
# EVALUATION
# ============================================================

true_labels = []
predicted_labels = []

inference_times = []


with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(
            device
        )

        if device.type == "cuda":
            torch.cuda.synchronize()


        start_time = time.perf_counter()


        outputs = model(
            images
        )


        if device.type == "cuda":
            torch.cuda.synchronize()


        end_time = time.perf_counter()


        inference_time_ms = (
            end_time - start_time
        ) * 1000.0


        inference_times.append(
            inference_time_ms
        )


        _, predicted = torch.max(
            outputs,
            1
        )


        true_labels.append(
            labels.item()
        )

        predicted_labels.append(
            predicted.item()
        )


# ============================================================
# METRICS
# Helmet is treated as the positive class
# ============================================================

accuracy = accuracy_score(
    true_labels,
    predicted_labels
)

precision = precision_score(
    true_labels,
    predicted_labels,
    pos_label=helmet_class
)

recall = recall_score(
    true_labels,
    predicted_labels,
    pos_label=helmet_class
)

f1 = f1_score(
    true_labels,
    predicted_labels,
    pos_label=helmet_class
)

cm = confusion_matrix(
    true_labels,
    predicted_labels,
    labels=[
        helmet_class,
        no_helmet_class
    ]
)

average_inference_time = (
    sum(inference_times)
    / len(inference_times)
)


report = classification_report(
    true_labels,
    predicted_labels,
    target_names=test_dataset.classes,
    digits=2
)


# ============================================================
# PRINT RESULTS
# ============================================================

print()

print(
    "========== HELMET CNN V2 TEST RESULTS =========="
)

print(
    f"Accuracy:  "
    f"{accuracy * 100:.2f}%"
)

print(
    f"Precision: "
    f"{precision * 100:.2f}%"
)

print(
    f"Recall:    "
    f"{recall * 100:.2f}%"
)

print(
    f"F1 Score:  "
    f"{f1 * 100:.2f}%"
)

print(
    f"Average CNN inference time: "
    f"{average_inference_time:.3f} ms/image"
)

print()

print(
    "Confusion Matrix:"
)

print(
    cm
)

print()

print(
    "Classification Report:"
)

print(
    report
)


# ============================================================
# SAVE CONFUSION MATRIX
# ============================================================

fig, ax = plt.subplots(
    figsize=(6, 5)
)

image = ax.imshow(
    cm
)

plt.colorbar(
    image,
    ax=ax
)

ax.set_xticks(
    [0, 1]
)

ax.set_yticks(
    [0, 1]
)

ax.set_xticklabels(
    [
        "helmet",
        "no_helmet"
    ]
)

ax.set_yticklabels(
    [
        "helmet",
        "no_helmet"
    ]
)

ax.set_xlabel(
    "Predicted Label"
)

ax.set_ylabel(
    "True Label"
)

ax.set_title(
    "Helmet Custom CNN V2 Confusion Matrix"
)


for i in range(
    cm.shape[0]
):

    for j in range(
        cm.shape[1]
    ):

        ax.text(
            j,
            i,
            str(cm[i, j]),
            ha="center",
            va="center"
        )


plt.tight_layout()

plt.savefig(
    CM_PATH,
    dpi=300
)

plt.close()


# ============================================================
# SAVE RESULTS
# ============================================================

with open(
    RESULTS_PATH,
    "w"
) as f:

    f.write(
        "HELMET CUSTOM CNN V2 TEST RESULTS\n"
    )

    f.write(
        "=================================\n\n"
    )

    f.write(
        f"Accuracy:  "
        f"{accuracy * 100:.2f}%\n"
    )

    f.write(
        f"Precision: "
        f"{precision * 100:.2f}%\n"
    )

    f.write(
        f"Recall:    "
        f"{recall * 100:.2f}%\n"
    )

    f.write(
        f"F1 Score:  "
        f"{f1 * 100:.2f}%\n"
    )

    f.write(
        f"Average inference time: "
        f"{average_inference_time:.3f} "
        f"ms/image\n\n"
    )

    f.write(
        "Confusion Matrix:\n"
    )

    f.write(
        str(cm)
    )

    f.write(
        "\n\nClassification Report:\n"
    )

    f.write(
        report
    )


print()

print(
    "Confusion matrix saved to:"
)

print(
    CM_PATH
)

print(
    "Results saved to:"
)

print(
    RESULTS_PATH
)
