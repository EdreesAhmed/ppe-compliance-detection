import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image


IMAGE_PATH = "outputs/regions/face.jpg"
MODEL_PATH = "models/glasses_cnn_v2.pth"


device = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

print("Using device:", device)


# ============================================================
# CUSTOM GLASSES CNN V2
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

            nn.AdaptiveAvgPool2d(
                (1, 1)
            )
        )


        self.classifier = nn.Sequential(

            nn.Flatten(),

            nn.Dropout(0.40),

            nn.Linear(
                256,
                128
            ),

            nn.ReLU(),

            nn.Dropout(0.30),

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
# PREPROCESS FACE
# ============================================================

transform = transforms.Compose([

    transforms.Resize(
        (224, 224)
    ),

    transforms.ToTensor()
])


image = Image.open(
    IMAGE_PATH
).convert("RGB")


image_tensor = transform(
    image
).unsqueeze(0).to(
    device
)


# ============================================================
# PREDICT
#
# ImageFolder class order:
# 0 = glasses
# 1 = no_glasses
# ============================================================

with torch.no_grad():

    output = model(
        image_tensor
    )

    probabilities = torch.softmax(
        output,
        dim=1
    )[0]


glasses_confidence = float(
    probabilities[0]
)

no_glasses_confidence = float(
    probabilities[1]
)


print()

print(
    "========== LIVE GLASSES V2 TEST =========="
)

print(
    f"Glasses confidence:    "
    f"{glasses_confidence:.3f}"
)

print(
    f"No-glasses confidence: "
    f"{no_glasses_confidence:.3f}"
)

print()


if glasses_confidence >= 0.70:

    decision = "PASS"

elif glasses_confidence <= 0.30:

    decision = "FAIL"

else:

    decision = "UNCERTAIN"


print(
    "Current threshold decision:",
    decision
)

print(
    "=========================================="
)
