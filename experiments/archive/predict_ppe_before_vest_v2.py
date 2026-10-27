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

print("Using device:", device)


# ============================================================
# ORIGINAL CUSTOM CNN V1
#
# Currently used for:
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
# CUSTOM CNN V2
#
# Currently used for:
# - helmet
# - glasses
#
# Same architecture, independently trained weights.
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
# IMAGE TRANSFORMS
# ============================================================

transform_v1 = transforms.Compose([

    transforms.Resize(
        (128, 128)
    ),

    transforms.ToTensor()
])


transform_v2 = transforms.Compose([

    transforms.Resize(
        (224, 224)
    ),

    transforms.ToTensor()
])


# ============================================================
# LOAD HELMET CNN V2
# ============================================================

helmet_model = CustomCNNv2().to(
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
# LOAD GLASSES CNN V2
# ============================================================

glasses_model = CustomCNNv2().to(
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
# LOAD VEST CNN V1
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
# LOAD GLOVE CNN V1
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


    if isinstance(
        model,
        CustomCNNv2
    ):

        image_tensor = transform_v2(
            image
        )

    else:

        image_tensor = transform_v1(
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
# PPE-SPECIFIC THRESHOLDS
# ============================================================

THRESHOLDS = {

    "helmet": {
        "pass": 0.80,
        "fail": 0.30
    },

    "glasses": {
        "pass": 0.75,
        "fail": 0.30
    },

    # Temporary thresholds until
    # V2 calibration is completed
    "vest": {
        "pass": 0.70,
        "fail": 0.30
    },

    "glove": {
        "pass": 0.70,
        "fail": 0.30
    }
}


# ============================================================
# THREE-STATE DECISION
# ============================================================

def decision(
    confidence,
    ppe_type
):

    thresholds = THRESHOLDS[
        ppe_type
    ]

    pass_threshold = thresholds[
        "pass"
    ]

    fail_threshold = thresholds[
        "fail"
    ]


    if confidence >= pass_threshold:

        return "PASS"

    elif confidence <= fail_threshold:

        return "FAIL"

    else:

        return "UNCERTAIN"
