import torch
import torch.nn as nn

from torchvision import transforms
from PIL import Image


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
# ORIGINAL CUSTOM CNN
#
# Used for:
# - glasses
# - vest
# - gloves
# ============================================================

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

            nn.AdaptiveAvgPool2d(
                (1, 1)
            )
        )


        self.classifier = nn.Sequential(

            nn.Flatten(),

            nn.Dropout(
                0.3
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
# IMPROVED CUSTOM HELMET CNN V2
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

        return self.classifier(x)


# ============================================================
# TRANSFORMS
# ============================================================

standard_transform = transforms.Compose([

    transforms.Resize(
        (128, 128)
    ),

    transforms.ToTensor()
])


helmet_transform = transforms.Compose([

    transforms.Resize(
        (224, 224)
    ),

    transforms.ToTensor()
])


# ============================================================
# LOAD HELMET V2
# ============================================================

helmet_model = HelmetCNNv2().to(
    device
)

helmet_model.load_state_dict(

    torch.load(
        "models/helmet_cnn_v2.pth",
        map_location=device,
        weights_only=True
    )
)

helmet_model.eval()


# ============================================================
# LOAD GLASSES
# ============================================================

# ============================================================
# LOAD GLASSES CNN V2
#
# Uses the same custom V2 architecture as helmet.
# It is independently trained using the glasses dataset.
# ============================================================

glasses_model = HelmetCNNv2().to(
    device
)

glasses_model.load_state_dict(
    torch.load(
        "models/glasses_cnn_v2.pth",
        map_location=device,
        weights_only=True
    )
)

glasses_model.eval()



# ============================================================
# LOAD VEST
# ============================================================

vest_model = PPEClassifier().to(
    device
)

vest_model.load_state_dict(

    torch.load(
        "models/vest_cnn.pth",
        map_location=device,
        weights_only=True
    )
)

vest_model.eval()


# ============================================================
# LOAD GLOVE
# ============================================================

glove_model = PPEClassifier().to(
    device
)

glove_model.load_state_dict(

    torch.load(
        "models/glove_cnn.pth",
        map_location=device,
        weights_only=True
    )
)

glove_model.eval()


print(
    "All PPE models loaded successfully."
)


# ============================================================
# PREDICTION
# ============================================================

def predict(
    model,
    image_path,
    positive_class
):

    image = Image.open(
        image_path
    ).convert(
        "RGB"
    )


    # Helmet V2 uses 224 x 224
    if isinstance(
        model,
        HelmetCNNv2
    ):

        image_tensor = helmet_transform(
            image
        )

    # Other CNNs use 128 x 128
    else:

        image_tensor = standard_transform(
            image
        )


    image_tensor = (
        image_tensor
        .unsqueeze(0)
        .to(device)
    )


    with torch.no_grad():

        output = model(
            image_tensor
        )

        probabilities = torch.softmax(
            output,
            dim=1
        )


    confidence = float(
        probabilities[
            0,
            positive_class
        ]
    )


    return confidence


# ============================================================
# THREE-STATE DECISION
# ============================================================

PASS_THRESHOLD = 0.70
FAIL_THRESHOLD = 0.30


def decision(
    confidence
):

    if confidence >= PASS_THRESHOLD:

        return "PASS"

    elif confidence <= FAIL_THRESHOLD:

        return "FAIL"

    else:

      return "UNCERTAIN"
