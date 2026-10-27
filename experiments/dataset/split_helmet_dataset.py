import os
import random
import shutil
from collections import defaultdict

random.seed(42)

ROOT = "data/processed/helmet"

POS_DIR = os.path.join(ROOT, "helmet")
NEG_DIR = os.path.join(ROOT, "no_helmet")

SPLITS = ["train", "val", "test"]


def source_name(filename):
    # Example:
    # pexels-photo-12345_2.jpg
    # becomes:
    # pexels-photo-12345
    stem = os.path.splitext(filename)[0]
    return stem.rsplit("_", 1)[0]


# --------------------------------------------------
# Collect files and group them by original SH17 image
# --------------------------------------------------

groups = defaultdict(lambda: {"helmet": [], "no_helmet": []})

for filename in os.listdir(POS_DIR):
    if filename.lower().endswith((".jpg", ".jpeg", ".png")):
        groups[source_name(filename)]["helmet"].append(filename)

for filename in os.listdir(NEG_DIR):
    if filename.lower().endswith((".jpg", ".jpeg", ".png")):
        groups[source_name(filename)]["no_helmet"].append(filename)


# --------------------------------------------------
# Split original source images: 70 / 15 / 15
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
# Create output directories
# --------------------------------------------------

for split in SPLITS:
    for class_name in ["helmet", "no_helmet"]:

        out_dir = os.path.join(ROOT, split, class_name)

        if os.path.exists(out_dir):
            shutil.rmtree(out_dir)

        os.makedirs(out_dir, exist_ok=True)


# --------------------------------------------------
# Build each balanced split
# --------------------------------------------------

for split in SPLITS:

    positives = []
    negatives = []

    for source in split_sources[split]:

        positives.extend(
            groups[source]["helmet"]
        )

        negatives.extend(
            groups[source]["no_helmet"]
        )

    # Balance negatives to number of positives
    random.shuffle(negatives)

    negatives = negatives[:len(positives)]

    # Copy helmet images
    for filename in positives:

        src = os.path.join(POS_DIR, filename)

        dst = os.path.join(
            ROOT,
            split,
            "helmet",
            filename
        )

        shutil.copy2(src, dst)

    # Copy no-helmet images
    for filename in negatives:

        src = os.path.join(NEG_DIR, filename)

        dst = os.path.join(
            ROOT,
            split,
            "no_helmet",
            filename
        )

        shutil.copy2(src, dst)

    print()
    print(split.upper())
    print("Helmet:", len(positives))
    print("No helmet:", len(negatives))


print()
print("Dataset split complete.")

