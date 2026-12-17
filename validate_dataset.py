
from pathlib import Path
import yaml
import pandas as pd

ROOT = Path.cwd()

with open(ROOT / "data.yaml", "r") as f:
    config = yaml.safe_load(f)

nc = config["nc"]
names = config["names"]

print("Dataset:", config.get("roboflow", {}).get("project"))
print("Classes:", names)

issues = []

for split in ["train", "valid"]:
    image_dir = ROOT / split / "images"
    label_dir = ROOT / split / "labels"

    if not image_dir.exists() or not label_dir.exists():
        issues.append({"split": split, "file": "-", "issue": "Folder missing"})
        continue

    images = list(image_dir.glob("*"))
    labels = list(label_dir.glob("*.txt"))

    image_stems = {p.stem for p in images}
    label_stems = {p.stem for p in labels}

    print(f"\n{split.upper()}: {len(images)} images, {len(labels)} labels")

    for img in images:
        if img.stem not in label_stems:
            issues.append({"split": split, "file": img.name, "issue": "Missing label"})

    for label in labels:
        if label.stem not in image_stems:
            issues.append({"split": split, "file": label.name, "issue": "Image missing"})
            continue

        seen = set()
        lines = label.read_text().splitlines()

        for line_no, line in enumerate(lines, 1):
            parts = line.split()

            try:
                if len(parts) < 5:
                    raise ValueError("Too few values")

                class_id = int(parts[0])
                coords = list(map(float, parts[1:]))

                if not 0 <= class_id < nc:
                    raise ValueError(f"Invalid class ID: {class_id}")

                if len(coords) == 4:
                    if coords[2] <= 0 or coords[3] <= 0:
                        raise ValueError("Invalid box dimensions")
                elif len(coords) >= 6 and len(coords) % 2 == 0:
                    pass
                else:
                    raise ValueError("Invalid box or polygon format")

                if not all(0 <= v <= 1 for v in coords):
                    raise ValueError("Coordinate outside 0-1 range")

                if line in seen:
                    raise ValueError("Duplicate annotation")

                seen.add(line)

            except ValueError as error:
                issues.append({
                    "split": split,
                    "file": label.name,
                    "issue": f"Line {line_no}: {error}"
                })

if issues:
    pd.DataFrame(issues).to_csv(ROOT / "validation_report.csv", index=False)
    print("\nIssues found:", len(issues))
    for item in issues:
        print(item)
    print("\nReport saved: validation_report.csv")
else:
    print("\nNo validation issues found!")

print("\nDataset validation completed.")
