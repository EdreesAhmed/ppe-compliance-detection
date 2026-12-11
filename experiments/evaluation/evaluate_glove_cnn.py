import os
import time
import torch
import torch.nn as nn

from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

import matplotlib.pyplot as plt


# --------------------------------------------------
# Configuration
# --------------------------------------------------

DATA_DIR = "data/processed/gloves/test"
MODEL_PATH = "models/archive/glove_cnn.pth"
OUTPUT_DIR = "outputs/metrics"

IMAGE_SIZE = 128
BATCH_SIZE = 32

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

print("Using device:", DEVICE)


# --------------------------------------------------
# Test preprocessing
# --------------------------------------------------

test_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
])


test_dataset = datasets.ImageFolder(
    DATA_DIR,
    transform=test_transform
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

print("Classes:", test_dataset.classes)
print("Test images:", len(test_dataset))


# --------------------------------------------------
# CNN architecture
# --------------------------------------------------

class GloveCNN(nn.Module):

    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(

            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )

        self.pool = nn.AdaptiveAvgPool2d((1, 1))

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(128, 2)
        )

    def forward(self, x):

        x = self.features(x)
        x = self.pool(x)
        x = self.classifier(x)

        return x


# --------------------------------------------------
# Load trained model
# --------------------------------------------------

model = GloveCNN().to(DEVICE)

state_dict = torch.load(
    MODEL_PATH,
    map_location=DEVICE,
    weights_only=True
)

model.load_state_dict(state_dict)

model.eval()


# --------------------------------------------------
# Evaluation
# --------------------------------------------------

all_labels = []
all_predictions = []

total_inference_time = 0.0
total_images = 0


with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(DEVICE)

        if DEVICE.type == "cuda":
            torch.cuda.synchronize()

        start = time.perf_counter()

        outputs = model(images)

        if DEVICE.type == "cuda":
            torch.cuda.synchronize()

        end = time.perf_counter()

        total_inference_time += end - start
        total_images += images.size(0)

        _, predictions = torch.max(
            outputs,
            1
        )

        all_labels.extend(
            labels.numpy()
        )

        all_predictions.extend(
            predictions.cpu().numpy()
        )


# --------------------------------------------------
# Metrics
# --------------------------------------------------

accuracy = accuracy_score(
    all_labels,
    all_predictions
)

# ImageFolder alphabetical order:
#
# 0 = glove
# 1 = no_glove
#
# Glove is our positive PPE class.

precision = precision_score(
    all_labels,
    all_predictions,
    pos_label=0
)

recall = recall_score(
    all_labels,
    all_predictions,
    pos_label=0
)

f1 = f1_score(
    all_labels,
    all_predictions,
    pos_label=0
)

cm = confusion_matrix(
    all_labels,
    all_predictions
)

avg_inference_ms = (
    total_inference_time / total_images
) * 1000


# --------------------------------------------------
# Print results
# --------------------------------------------------

print()
print("========== GLOVE CNN TEST RESULTS ==========")

print(
    f"Accuracy:  {accuracy * 100:.2f}%"
)

print(
    f"Precision: {precision * 100:.2f}%"
)

print(
    f"Recall:    {recall * 100:.2f}%"
)

print(
    f"F1 Score:  {f1 * 100:.2f}%"
)

print(
    f"Average CNN inference time: "
    f"{avg_inference_ms:.3f} ms/image"
)

print()
print("Confusion Matrix:")
print(cm)

print()
print("Classification Report:")

print(
    classification_report(
        all_labels,
        all_predictions,
        target_names=test_dataset.classes
    )
)


# --------------------------------------------------
# Save confusion matrix
# --------------------------------------------------

fig, ax = plt.subplots()

ax.imshow(cm)

ax.set_xticks([0, 1])
ax.set_yticks([0, 1])

ax.set_xticklabels(
    test_dataset.classes
)

ax.set_yticklabels(
    test_dataset.classes
)

ax.set_xlabel("Predicted")
ax.set_ylabel("Actual")

ax.set_title(
    "Glove CNN Confusion Matrix"
)

for i in range(2):
    for j in range(2):

        ax.text(
            j,
            i,
            str(cm[i, j]),
            ha="center",
            va="center"
        )

plt.tight_layout()

plot_path = os.path.join(
    OUTPUT_DIR,
    "glove_confusion_matrix.png"
)

plt.savefig(
    plot_path,
    dpi=200
)

plt.close()

print()
print("Confusion matrix saved to:")
print(plot_path)


# --------------------------------------------------
# Save results
# --------------------------------------------------

results_path = os.path.join(
    OUTPUT_DIR,
    "glove_results.txt"
)

with open(results_path, "w") as f:

    f.write("Glove CNN Test Results\n")
    f.write("======================\n")

    f.write(
        f"Accuracy: {accuracy * 100:.2f}%\n"
    )

    f.write(
        f"Precision: {precision * 100:.2f}%\n"
    )

    f.write(
        f"Recall: {recall * 100:.2f}%\n"
    )

    f.write(
        f"F1 Score: {f1 * 100:.2f}%\n"
    )

    f.write(
        f"Average inference time: "
        f"{avg_inference_ms:.3f} ms/image\n"
    )

    f.write("\nConfusion Matrix:\n")
    f.write(str(cm))


print("Results saved to:")
print(results_path)
