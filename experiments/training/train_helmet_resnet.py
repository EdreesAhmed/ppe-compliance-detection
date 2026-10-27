import os
import copy
import torch
import torch.nn as nn
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader


# --------------------------------------------------
# Settings
# --------------------------------------------------

TRAIN_DIR = "data/processed/helmet/train"
VAL_DIR = "data/processed/helmet/val"

MODEL_PATH = "models/helmet_resnet18.pth"

BATCH_SIZE = 32
NUM_EPOCHS = 15
LEARNING_RATE = 0.0001

os.makedirs(
    "models",
    exist_ok=True
)


# --------------------------------------------------
# Device
# --------------------------------------------------

device = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

print(
    "Using device:",
    device
)


# --------------------------------------------------
# ImageNet normalization
#
# ResNet-18 was pretrained on ImageNet,
# so we use the same normalization.
# --------------------------------------------------

imagenet_mean = [
    0.485,
    0.456,
    0.406
]

imagenet_std = [
    0.229,
    0.224,
    0.225
]


# --------------------------------------------------
# Training augmentation
# --------------------------------------------------

train_transform = transforms.Compose([

    transforms.Resize(
        (256, 256)
    ),

    transforms.RandomResizedCrop(
        224,
        scale=(0.80, 1.00)
    ),

    transforms.RandomHorizontalFlip(
        p=0.5
    ),

    transforms.RandomRotation(
        10
    ),

    transforms.ColorJitter(
        brightness=0.2,
        contrast=0.2
    ),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=imagenet_mean,
        std=imagenet_std
    )
])


# --------------------------------------------------
# Validation preprocessing
# --------------------------------------------------

val_transform = transforms.Compose([

    transforms.Resize(
        (224, 224)
    ),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=imagenet_mean,
        std=imagenet_std
    )
])


# --------------------------------------------------
# Datasets
# --------------------------------------------------

train_dataset = datasets.ImageFolder(
    TRAIN_DIR,
    transform=train_transform
)

val_dataset = datasets.ImageFolder(
    VAL_DIR,
    transform=val_transform
)


print(
    "Classes:",
    train_dataset.classes
)

print(
    "Training images:",
    len(train_dataset)
)

print(
    "Validation images:",
    len(val_dataset)
)


# --------------------------------------------------
# Data loaders
#
# num_workers=0 is important on your system.
# --------------------------------------------------

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,
    pin_memory=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=True
)


# --------------------------------------------------
# Load pretrained ResNet-18
# --------------------------------------------------

print()
print(
    "Loading pretrained ResNet-18..."
)

weights = models.ResNet18_Weights.DEFAULT

model = models.resnet18(
    weights=weights
)


# --------------------------------------------------
# Freeze early pretrained layers
# --------------------------------------------------

for parameter in model.parameters():

    parameter.requires_grad = False


# --------------------------------------------------
# Fine-tune the final residual block
# --------------------------------------------------

for parameter in model.layer4.parameters():

    parameter.requires_grad = True


# --------------------------------------------------
# Replace final classifier
# --------------------------------------------------

num_features = model.fc.in_features

model.fc = nn.Sequential(

    nn.Dropout(
        p=0.3
    ),

    nn.Linear(
        num_features,
        2
    )
)


model = model.to(
    device
)


# --------------------------------------------------
# Loss
# --------------------------------------------------

criterion = nn.CrossEntropyLoss()


# --------------------------------------------------
# Optimizer
#
# Only parameters with requires_grad=True
# will be updated.
# --------------------------------------------------

trainable_parameters = [

    p

    for p in model.parameters()

    if p.requires_grad
]


optimizer = torch.optim.AdamW(
    trainable_parameters,
    lr=LEARNING_RATE,
    weight_decay=0.0001
)


# --------------------------------------------------
# Count parameters
# --------------------------------------------------

total_params = sum(
    p.numel()
    for p in model.parameters()
)

trainable_params = sum(
    p.numel()
    for p in model.parameters()
    if p.requires_grad
)


print()
print(
    f"Total parameters: "
    f"{total_params:,}"
)

print(
    f"Trainable parameters: "
    f"{trainable_params:,}"
)

print()


# --------------------------------------------------
# Training
# --------------------------------------------------

best_val_accuracy = 0.0
best_model_state = None


for epoch in range(
    NUM_EPOCHS
):

    # ==============================================
    # TRAIN
    # ==============================================

    model.train()

    train_loss = 0.0
    train_correct = 0
    train_total = 0


    for images, labels in train_loader:

        images = images.to(
            device,
            non_blocking=True
        )

        labels = labels.to(
            device,
            non_blocking=True
        )


        optimizer.zero_grad()


        outputs = model(
            images
        )


        loss = criterion(
            outputs,
            labels
        )


        loss.backward()

        optimizer.step()


        train_loss += (
            loss.item()
            * images.size(0)
        )


        _, predicted = torch.max(
            outputs,
            1
        )


        train_total += (
            labels.size(0)
        )


        train_correct += (
            predicted == labels
        ).sum().item()


    train_loss /= train_total

    train_accuracy = (
        100.0
        * train_correct
        / train_total
    )


    # ==============================================
    # VALIDATION
    # ==============================================

    model.eval()

    val_loss = 0.0
    val_correct = 0
    val_total = 0


    with torch.no_grad():

        for images, labels in val_loader:

            images = images.to(
                device,
                non_blocking=True
            )

            labels = labels.to(
                device,
                non_blocking=True
            )


            outputs = model(
                images
            )


            loss = criterion(
                outputs,
                labels
            )


            val_loss += (
                loss.item()
                * images.size(0)
            )


            _, predicted = torch.max(
                outputs,
                1
            )


            val_total += (
                labels.size(0)
            )


            val_correct += (
                predicted == labels
            ).sum().item()


    val_loss /= val_total

    val_accuracy = (
        100.0
        * val_correct
        / val_total
    )


    # ==============================================
    # Print epoch
    # ==============================================

    print(
        f"Epoch "
        f"{epoch + 1:02d}/"
        f"{NUM_EPOCHS} "
        f"| "
        f"Train Loss: "
        f"{train_loss:.4f} "
        f"| "
        f"Train Acc: "
        f"{train_accuracy:.2f}% "
        f"| "
        f"Val Loss: "
        f"{val_loss:.4f} "
        f"| "
        f"Val Acc: "
        f"{val_accuracy:.2f}%"
    )


    # ==============================================
    # Save best validation model in memory
    # ==============================================

    if val_accuracy > best_val_accuracy:

        best_val_accuracy = (
            val_accuracy
        )

        best_model_state = copy.deepcopy(
            model.state_dict()
        )


# --------------------------------------------------
# Save best model
# --------------------------------------------------

if best_model_state is not None:

    torch.save(
        best_model_state,
        MODEL_PATH
    )


print()
print(
    "Training complete."
)

print(
    f"Best validation accuracy: "
    f"{best_val_accuracy:.2f}%"
)

print(
    "Model saved to:",
    MODEL_PATH
)
