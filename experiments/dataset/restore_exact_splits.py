from pathlib import Path
from collections import Counter
import shutil

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MANIFEST = (
    PROJECT_ROOT
    / "reproducibility"
    / "exact_dataset_splits.txt"
)

EXPECTED_COUNTS = {
    "helmet": {"train": 1008, "val": 174, "test": 192},
    "glasses": {"train": 2096, "val": 430, "test": 446},
    "vest": {"train": 600, "val": 112, "test": 122},
    "gloves": {"train": 3764, "val": 862, "test": 808}
}


def main():

    entries = MANIFEST.read_text().splitlines()

    missing = []
    planned = []
    counts = Counter()

    for entry in entries:

        if not entry.strip():
            continue

        relative = Path(entry)
        parts = relative.parts

        if (
            len(parts) != 6
            or parts[:2] != ("data", "processed")
            or parts[3] not in ("train", "val", "test")
            or ".." in parts
        ):
            raise ValueError(f"Unexpected path: {entry}")

        _, _, ppe, split, class_name, filename = parts

        source = (
            PROJECT_ROOT / "data" / "processed"
            / ppe / class_name / filename
        )

        destination = PROJECT_ROOT / relative

        if not source.is_file():
            missing.append(str(source))

        planned.append((source, destination))
        counts[(ppe, split)] += 1

    if missing:
        print("Missing source crops:", len(missing))

        for path in missing[:20]:
            print(path)

        raise SystemExit(
            "Run the dataset building scripts first."
        )

    if len(planned) != 10614:
        raise SystemExit("Unexpected total sample count.")

    if len({dst for _, dst in planned}) != len(planned):
        raise SystemExit("Duplicate manifest destinations.")

    for ppe, splits in EXPECTED_COUNTS.items():
        for split, expected in splits.items():

            actual = counts[(ppe, split)]

            if actual != expected:
                raise SystemExit(
                    f"{ppe}/{split}: "
                    f"expected {expected}, found {actual}"
                )

    # Protect existing files and original splits.

    destinations = {dst for _, dst in planned}

    for ppe, splits in EXPECTED_COUNTS.items():
        for split in splits:

            folder = (
                PROJECT_ROOT / "data" / "processed"
                / ppe / split
            )

            if folder.exists():
                extras = [
                    p for p in folder.rglob("*")
                    if p.is_file() and p not in destinations
                ]

                if extras:
                    raise SystemExit(
                        f"Unexpected existing files in {folder}. "
                        "Use a clean reconstruction directory."
                    )

    for source, destination in planned:

        destination.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        if not destination.exists():
            shutil.copy2(source, destination)

    print("Dataset split restoration complete.")

    for (ppe, split), count in sorted(counts.items()):
        print(ppe, split, count)

    print("Total samples:", len(planned))


if __name__ == "__main__":
    main()
