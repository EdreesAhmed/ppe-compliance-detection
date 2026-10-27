import os
import random
import shutil
from collections import defaultdict

random.seed(42)

ROOT = "data/processed/glasses"

POS_DIR = os.path.join(ROOT, "glasses")
NEG_DIR = os.path.join(ROOT, "no_glasses")

SPLITS = ["train", "val", "test"]


def source_name(filename):
    stem = os.path.splitext(filename)[0]
    return stem.rsplit("_", 1)[0]


groups = defaultdict(lambda: {
    "glasses": [],
    "no_glasses": []
})

for filename in os.listdir(POS_DIR):
    if filename.lower().endswith((".jpg", ".jpeg", ".png")):
        groups[source_name(filename)]["glasses"].append(filename)

for filename in os.listdir(NEG_DIR):
    if filename.lower().endswith((".jpg", ".jpeg", ".png")):
        groups[source_name(filename)]["no_glasses"].append(filename)


# Split original source images 70 / 15 / 15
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


# Create clean output directories
for split in SPLITS:
    for class_name in ["glasses", "no_glasses"]:

        out_dir = os.path.join(
            ROOT,
            split,
            class_name
        )

        if os.path.exists(out_dir):
            shutil.rmtree(out_dir)

        os.makedirs(out_dir, exist_ok=True)


# Build balanced splits
for split in SPLITS:

    positives = []
    negatives = []

    for source in split_sources[split]:

        positives.extend(
            groups[source]["glasses"]
        )

        negatives.extend(
            groups[source]["no_glasses"]
        )

    random.shuffle(negatives)

    # Match negative count to positive count
    negatives = negatives[:len(positives)]

    for filename in positives:

        src = os.path.join(
            POS_DIR,
            filename
        )

        dst = os.path.join(
            ROOT,
            split,
            "glasses",
            filename
        )

        shutil.copy2(src, dst)

    for filename in negatives:

        src = os.path.join(
            NEG_DIR,
            filename
        )

        dst = os.path.join(
            ROOT,
            split,
            "no_glasses",
            filename
        )

        shutil.copy2(src, dst)

    print()
    print(split.upper())
    print("Glasses:", len(positives))
    print("No glasses:", len(negatives))


print()
print("Glasses dataset split complete.")
