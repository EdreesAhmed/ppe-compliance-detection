import torch
import torch.nn as nn

from torchvision import transforms
from PIL import Image


# ============================================================
# SETTINGS
# ============================================================

LEFT_HAND_PATH = "outputs/regions/left_hand.jpg"
RIGHT_HAND_PATH = "outputs/regions/right_hand.jpg"

MODEL_PATH = "models/glove_cnn_v2.pth"

PASS_THRESHOLD = 0.90
FAIL_THRESHOLD = 0.30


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
# TRANSFORM
# ============================================================

transform = transforms.Compose([

    transforms.Resize(
        (224, 224)
    ),

    transforms.ToTensor()
])


# ============================================================
# PREDICTION FUNCTION
#
# ImageFolder order:
# 0 = glove
# 1 = no_glove
# ============================================================

def predict_hand(image_path):

    image = Image.open(
        image_path
    ).convert(
        "RGB"
    )


    image_tensor = transform(
        image
    ).unsqueeze(0).to(
        device
    )


    with torch.no_grad():

        output = model(
            image_tensor
        )

        probabilities = torch.softmax(
            output,
            dim=1
        )[0]


    glove_confidence = float(
        probabilities[0]
    )

    no_glove_confidence = float(
        probabilities[1]
    )


    if glove_confidence >= PASS_THRESHOLD:

        status = "PASS"

    elif glove_confidence <= FAIL_THRESHOLD:

        status = "FAIL"

    else:

        status = "UNCERTAIN"


    return (
        glove_confidence,
        no_glove_confidence,
        status
    )


# ============================================================
# LEFT HAND
# ============================================================

left_glove, left_no_glove, left_status = predict_hand(
    LEFT_HAND_PATH
)


# ============================================================
# RIGHT HAND
# ============================================================

right_glove, right_no_glove, right_status = predict_hand(
    RIGHT_HAND_PATH
)


# ============================================================
# RESULTS
# ============================================================

print()

print(
    "========== LIVE GLOVE V2 TEST =========="
)

print()

print(
    "LEFT HAND"
)

print(
    f"Glove confidence:    "
    f"{left_glove:.3f}"
)

print(
    f"No-glove confidence: "
    f"{left_no_glove:.3f}"
)

print(
    f"Decision:            "
    f"{left_status}"
)


print()

print(
    "RIGHT HAND"
)

print(
    f"Glove confidence:    "
    f"{right_glove:.3f}"
)

print(
    f"No-glove confidence: "
    f"{right_no_glove:.3f}"
)

print(
    f"Decision:            "
    f"{right_status}"
)


print()

print(
    "========================================"
)
