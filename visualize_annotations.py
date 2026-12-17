
from pathlib import Path
from PIL import Image, ImageDraw

ROOT = Path.cwd()
OUTPUT = ROOT / "annotated_preview"
OUTPUT.mkdir(exist_ok=True)

for split in ["train", "valid"]:
    image_dir = ROOT / split / "images"
    label_dir = ROOT / split / "labels"

    for image_path in image_dir.glob("*"):
        label_path = label_dir / (image_path.stem + ".txt")

        if not label_path.exists():
            print("Missing label:", image_path.name)
            continue

        image = Image.open(image_path).convert("RGB")
        draw = ImageDraw.Draw(image)
        img_w, img_h = image.size

        for line in label_path.read_text().splitlines():
            parts = line.split()

            if len(parts) < 5:
                continue

            class_id = int(parts[0])
            coords = list(map(float, parts[1:]))

            if len(coords) == 4:
                # YOLO bounding box
                x, y, w, h = coords
                x1 = (x - w / 2) * img_w
                y1 = (y - h / 2) * img_h
                x2 = (x + w / 2) * img_w
                y2 = (y + h / 2) * img_h

                draw.rectangle(
                    [x1, y1, x2, y2],
                    outline="red",
                    width=3
                )

            elif len(coords) >= 6 and len(coords) % 2 == 0:
                # YOLO segmentation polygon
                points = [
                    (coords[i] * img_w, coords[i + 1] * img_h)
                    for i in range(0, len(coords), 2)
                ]

                draw.polygon(
                    points,
                    outline="lime",
                    width=3
                )

            draw.text(
                (max(0, x1 if len(coords) == 4 else points[0][0]),
                 max(0, y1 if len(coords) == 4 else points[0][1])),
                f"Class {class_id}",
                fill="yellow"
            )

        output_path = OUTPUT / f"{split}_{image_path.name}"
        image.save(output_path)
        print("Saved:", output_path.name)

print("\nVisualization completed!")
