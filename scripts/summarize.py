# NoStraOmic
# Description: This script runs inference using a trained YOLOv8 segmentation model on a given image or directory of images. It saves the results in an output directory and optionally saves the predictions in JSON format.
# author: Sajjad Khawari
# usage: python summarize.py 
#        --pred_json path/to/predictions.json 
#        --out_csv summary.csv


# Library imports
import argparse
import json
import csv
from pathlib import Path
from collections import Counter


# Class names corresponding to class IDs (0-9)
CLASS_NAMES = [
    "L3 alive",
    "L3 dead",
    "L3 hatched",
    "1 cell stage",
    "2 cell stage",
    "3 cell stage",
    "4 cell stage",
    ">4 cell stage",
    "Bean shaped stage",
    "Pre-larvae stage"
]

# Argument parsing function
def parse_args():
    parser = argparse.ArgumentParser(description="Summarize YOLO prediction results")

    parser.add_argument(
        "--pred_json",
        type=str,
        required=True,
        help="Path to predictions.json"
    )

    parser.add_argument(
        "--out_csv",
        type=str,
        default="summary.csv",
        help="Output CSV file"
    )

    return parser.parse_args()

# Function to load predictions from JSON file
def load_predictions(json_path):
    with open(json_path, "r") as f:
        return json.load(f)


def count_classes(predictions):
    counter = Counter()

    for image in predictions:
        for det in image.get("detections", []):
            cls_id = det["class_id"]
            counter[cls_id] += 1

    return counter

# Function to save the class counts to a CSV file
def save_csv(counter, output_path):
    with open(output_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["class_id", "class_name", "count"])

        for cls_id in sorted(counter.keys()):
            class_name = CLASS_NAMES[cls_id]
            count = counter[cls_id]
            writer.writerow([cls_id, class_name, count])

# Function to print a summary of the class counts to the console
def print_summary(counter):
    print("\n=== Summary ===")
    total = sum(counter.values())

    for cls_id in sorted(counter.keys()):
        class_name = CLASS_NAMES[cls_id]
        count = counter[cls_id]
        print(f"{class_name:20s}: {count}")

    print("------------------------")
    print(f"Total objects: {total}\n")

# Main function to orchestrate the summarization process
def main():
    args = parse_args()

    json_path = Path(args.pred_json)
    output_csv = Path(args.out_csv)

    predictions = load_predictions(json_path)
    counter = count_classes(predictions)

    print_summary(counter)
    save_csv(counter, output_csv)

    print(f"[INFO] CSV saved to {output_csv}")


if __name__ == "__main__":
    main()