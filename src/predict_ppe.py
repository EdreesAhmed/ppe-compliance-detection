import torch

from torchvision import transforms
from PIL import Image

from models import CustomCNNv2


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
# IMAGE TRANSFORM
#
# All CNN V2 models use 224 x 224 input.
# ============================================================

transform = transforms.Compose([

    transforms.Resize(
        (224, 224)
    ),

    transforms.ToTensor()
])


# ============================================================
# MODEL LOADING FUNCTION
# ============================================================

def load_model(model_path):

    model = CustomCNNv2().to(
        device
    )

    model.load_state_dict(

        torch.load(
            model_path,
            map_location=device,
            weights_only=True
        )
    )

    model.eval()

    return model


# ============================================================
# LOAD FOUR PPE MODELS
# ============================================================

helmet_model = load_model(
    "models/helmet_cnn_v2.pth"
)

glasses_model = load_model(
    "models/glasses_cnn_v2.pth"
)

vest_model = load_model(
    "models/vest_cnn_v2.pth"
)

glove_model = load_model(
    "models/glove_cnn_v2.pth"
)


print(
    "All PPE CNN V2 models loaded successfully."
)


# ============================================================
# FINAL VALIDATION-CALIBRATED THRESHOLDS
# ============================================================

THRESHOLDS = {

    "helmet": {
        "pass": 0.80,
        "fail": 0.10
    },

    "glasses": {
        "pass": 0.75,
        "fail": 0.10
    },

    "vest": {
        "pass": 0.90,
        "fail": 0.10
    },

    "glove": {
        "pass": 0.90,
        "fail": 0.03
    }
}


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

    image_tensor = transform(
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

def decision(
    confidence,
    ppe_type
):

    thresholds = THRESHOLDS[
        ppe_type
    ]


    if confidence >= thresholds["pass"]:

        return "PASS"


    elif confidence <= thresholds["fail"]:

        return "FAIL"


    else:

        return "UNCERTAIN"
