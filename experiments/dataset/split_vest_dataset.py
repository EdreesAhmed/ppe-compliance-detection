import os
import random
import shutil
from collections import defaultdict

random.seed(42)

ROOT = "data/processed/vest"

POS_DIR = os.path.join(ROOT, "vest")
NEG_DIR = os.path.join(ROOT, "no_vest")

SPLITS = ["train", "val", "test"]


def source_name(filename):
    # Example:
    # pexels-photo-12345_2.jpg
    # becomes:
    # pexels-photo-12345
    stem = os.path.splitext(filename)[0]
    return stem.rsplit("_", 1)[0]


# --------------------------------------------------
# Group crops by original SH17 source image
# --------------------------------------------------

groups = defaultdict(lambda: {
    "vest": [],
    "no_vest": []
})

for filename in os.listdir(POS_DIR):
    if filename.lower().endswith((".jpg", ".jpeg", ".png")):
        groups[source_name(filename)]["vest"].append(filename)

for filename in os.listdir(NEG_DIR):
    if filename.lower().endswith((".jpg", ".jpeg", ".png")):
        groups[source_name(filename)]["no_vest"].append(filename)


# --------------------------------------------------
# Split source images 70% / 15% / 15%
# --------------------------------------------------

source_images = list(groups.keys())
random.shuffle(source_images)

n = len(source_images)

train_end = int(0.70 * n)
val_end = int(0.85 * n)

split_sources = {
    "train": source_images[:train_end],
    "val": source_images[train_end:val_end],
    "test": source_images[val_end:]
}


# --------------------------------------------------
# Create fresh output folders
# --------------------------------------------------

for split in SPLITS:

    for class_name in ["vest", "no_vest"]:

        out_dir = os.path.join(
            ROOT,
            split,
            class_name
        )

        if os.path.exists(out_dir):
            shutil.rmtree(out_dir)

        os.makedirs(
            out_dir,
            exist_ok=True
        )


# --------------------------------------------------
# Build balanced train / val / test splits
# --------------------------------------------------

for split in SPLITS:

    positives = []
    negatives = []

    for source in split_sources[split]:

        positives.extend(
            groups[source]["vest"]
        )

        negatives.extend(
            groups[source]["no_vest"]
        )

    # Balance negative class to match positive class
    random.shuffle(negatives)

    negatives = negatives[:len(positives)]

    # Copy vest samples
    for filename in positives:

        src = os.path.join(
            POS_DIR,
            filename
        )

        dst = os.path.join(
            ROOT,
            split,
            "vest",
            filename
        )

        shutil.copy2(
            src,
            dst
        )

    # Copy no-vest samples
    for filename in negatives:

        src = os.path.join(
            NEG_DIR,
            filename
        )

        dst = os.path.join(
            ROOT,
            split,
            "no_vest",
            filename
        )

        shutil.copy2(
            src,
            dst
        )

    print()
    print(split.upper())
    print("Vest:", len(positives))
    print("No vest:", len(negatives))


print()
print("Vest dataset split complete.")
