import os

import torch
import torch.nn as nn

from torchvision import transforms
from PIL import Image


# --------------------------------------------------
# Configuration
# --------------------------------------------------

IMAGE_SIZE = 128

PASS_THRESHOLD = 0.70
FAIL_THRESHOLD = 0.30

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", DEVICE)


# --------------------------------------------------
# CNN architecture
# Same architecture used for all four PPE models
# --------------------------------------------------

class PPEClassifier(nn.Module):

    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(

            nn.Conv2d(
                3,
                32,
                kernel_size=3,
                padding=1
            ),

            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(
                32,
                64,
                kernel_size=3,
                padding=1
            ),

            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(
                64,
                128,
                kernel_size=3,
                padding=1
            ),

            nn.ReLU(),
            nn.MaxPool2d(2),
        )

        self.pool = nn.AdaptiveAvgPool2d(
            (1, 1)
        )

        self.classifier = nn.Sequential(

            nn.Flatten(),

            nn.Dropout(0.3),

            nn.Linear(
                128,
                2
            )
        )

    def forward(self, x):

        x = self.features(x)

        x = self.pool(x)

        x = self.classifier(x)

        return x


# --------------------------------------------------
# Image preprocessing
# --------------------------------------------------

transform = transforms.Compose([

    transforms.Resize(
        (IMAGE_SIZE, IMAGE_SIZE)
    ),

    transforms.ToTensor(),
])


# --------------------------------------------------
# Load one CNN model
# --------------------------------------------------

def load_model(model_path):

    model = PPEClassifier().to(DEVICE)

    state_dict = torch.load(
        model_path,
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(
        state_dict
    )

    model.eval()

    return model


# --------------------------------------------------
# Load all four PPE models
# --------------------------------------------------

helmet_model = load_model(
    "models/helmet_cnn.pth"
)

glasses_model = load_model(
    "models/glasses_cnn.pth"
)

vest_model = load_model(
    "models/vest_cnn.pth"
)

glove_model = load_model(
    "models/glove_cnn.pth"
)

print(
    "All PPE models loaded successfully."
)


# --------------------------------------------------
# Run one CNN prediction
# --------------------------------------------------

def predict(
    model,
    image_path,
    positive_class
):

    image = Image.open(
        image_path
    ).convert("RGB")

    image = transform(
        image
    )

    image = image.unsqueeze(
        0
    ).to(DEVICE)

    with torch.no_grad():

        outputs = model(
            image
        )

        probabilities = torch.softmax(
            outputs,
            dim=1
        )

    confidence = probabilities[
        0,
        positive_class
    ].item()

    return confidence


# --------------------------------------------------
# Convert confidence into system decision
# --------------------------------------------------

def decision(
    confidence,
    pass_threshold=PASS_THRESHOLD,
    fail_threshold=FAIL_THRESHOLD
):

    if confidence >= pass_threshold:

        return "PASS"

    elif confidence <= fail_threshold:

        return "FAIL"

    else:

        return "UNCERTAIN"


# --------------------------------------------------
# Find one test image from a folder
# --------------------------------------------------

def first_image(folder):

    files = sorted([

        filename

        for filename in os.listdir(folder)

        if filename.lower().endswith(
            (
                ".jpg",
                ".jpeg",
                ".png"
            )
        )
    ])

    if not files:

        return None

    return os.path.join(
        folder,
        files[0]
    )


# --------------------------------------------------
# Test all four CNNs
# --------------------------------------------------

if __name__ == "__main__":

    print()
    print(
        "Testing PPE models..."
    )
    print()


    # ----------------------------------------------
    # Select known PPE-positive validation examples
    # ----------------------------------------------

    helmet_image = first_image(
        "data/processed/helmet/val/helmet"
    )

    glasses_image = first_image(
        "data/processed/glasses/val/glasses"
    )

    vest_image = first_image(
        "data/processed/vest/val/vest"
    )

    glove_image = first_image(
        "data/processed/gloves/val/glove"
    )


    # ----------------------------------------------
    # Run CNN predictions
    #
    # Helmet:
    # class 0 = helmet
    #
    # Glasses:
    # class 0 = glasses
    #
    # Vest:
    # class 0 = no_vest
    # class 1 = vest
    #
    # Glove:
    # class 0 = glove
    # ----------------------------------------------

    helmet_conf = predict(
        helmet_model,
        helmet_image,
        positive_class=0
    )

    glasses_conf = predict(
        glasses_model,
        glasses_image,
        positive_class=0
    )

    vest_conf = predict(
        vest_model,
        vest_image,
        positive_class=1
    )

    glove_conf = predict(
        glove_model,
        glove_image,
        positive_class=0
    )


    # ----------------------------------------------
    # Display results
    # ----------------------------------------------

    print(
        f"Helmet:  "
        f"{helmet_conf:.3f}  "
        f"{decision(helmet_conf)}"
    )

    print(
        f"Glasses: "
        f"{glasses_conf:.3f}  "
        f"{decision(glasses_conf)}"
    )

    print(
        f"Vest:    "
        f"{vest_conf:.3f}  "
        f"{decision(vest_conf)}"
    )

    print(
        f"Glove:   "
        f"{glove_conf:.3f}  "
        f"{decision(glove_conf)}"
    )


    print()
    print(
        f"PASS threshold: >= "
        f"{PASS_THRESHOLD:.2f}"
    )

    print(
        f"FAIL threshold: <= "
        f"{FAIL_THRESHOLD:.2f}"
    )

    print(
        "Between thresholds: UNCERTAIN"
    )
