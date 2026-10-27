import os
import random
import shutil
from collections import defaultdict

random.seed(42)

ROOT = "data/processed/gloves"

POS_DIR = os.path.join(ROOT, "glove")
NEG_DIR = os.path.join(ROOT, "no_glove")

SPLITS = ["train", "val", "test"]


def source_name(filename):
    """
    Examples:

    pexels-photo-12345__glove_0.jpg
    pexels-photo-12345__hand_1.jpg

    Both become:

    pexels-photo-12345
    """

    stem = os.path.splitext(filename)[0]

    if "__glove_" in stem:
        return stem.split("__glove_")[0]

    if "__hand_" in stem:
        return stem.split("__hand_")[0]

    return stem


# --------------------------------------------------
# Group all crops by original SH17 source image
# --------------------------------------------------

groups = defaultdict(lambda: {
    "glove": [],
    "no_glove": []
})

for filename in os.listdir(POS_DIR):

    if filename.lower().endswith(
        (".jpg", ".jpeg", ".png")
    ):

        groups[source_name(filename)]["glove"].append(
            filename
        )


for filename in os.listdir(NEG_DIR):

    if filename.lower().endswith(
        (".jpg", ".jpeg", ".png")
    ):

        groups[source_name(filename)]["no_glove"].append(
            filename
        )


# --------------------------------------------------
# Split source images 70 / 15 / 15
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

    for class_name in [
        "glove",
        "no_glove"
    ]:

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
# Build balanced splits
# --------------------------------------------------

for split in SPLITS:

    positives = []
    negatives = []

    for source in split_sources[split]:

        positives.extend(
            groups[source]["glove"]
        )

        negatives.extend(
            groups[source]["no_glove"]
        )

    # Balance negatives to positive count
    random.shuffle(negatives)

    negatives = negatives[:len(positives)]

    # Copy glove samples
    for filename in positives:

        src = os.path.join(
            POS_DIR,
            filename
        )

        dst = os.path.join(
            ROOT,
            split,
            "glove",
            filename
        )

        shutil.copy2(
            src,
            dst
        )

    # Copy no-glove samples
    for filename in negatives:

        src = os.path.join(
            NEG_DIR,
            filename
        )

        dst = os.path.join(
            ROOT,
            split,
            "no_glove",
            filename
        )

        shutil.copy2(
            src,
            dst
        )

    print()
    print(split.upper())
    print("Glove:", len(positives))
    print("No glove:", len(negatives))


print()
print("Glove dataset split complete.")
