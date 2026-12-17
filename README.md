
# ADAS Road Image Annotation and Label Validation

## Project Overview
This project focuses on annotating road images for Advanced Driver Assistance Systems (ADAS) and validating the exported dataset.

## Tools Used
- Roboflow
- Python
- YOLOv8 Dataset Format
- Pandas
- PyYAML
- Pillow

## Dataset Details
- Total Images: 3
- Training Images: 2
- Validation Images: 1
- Exported Classes: 5

## Object Classes
- Bicycle
- Bus
- Car
- Pedestrian
- Truck

## Project Workflow
1. Created an object detection project in Roboflow.
2. Uploaded and annotated road images.
3. Exported the dataset in YOLOv8 format.
4. Developed a Python script to validate image-label matching and annotation coordinates.
5. Generated annotated image previews using Pillow.
6. Inspected bounding box and polygon annotation formats.

## Validation Checks
- Missing image-label pairs
- Invalid class IDs
- Invalid annotation formats
- Coordinate range validation
- Duplicate annotations

## Results
- 3 images exported.
- 3 corresponding label files found.
- No structural validation issues reported.
- Annotated preview images generated successfully.

## Note
This project covers dataset annotation and validation.
YOLO model training and detection accuracy evaluation are not included.
