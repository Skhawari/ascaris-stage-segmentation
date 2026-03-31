# NoStraOmic
# Description: This script runs inference using a trained YOLOv8 segmentation model on a given image or directory of images. It saves the results in an output directory and optionally saves the predictions in JSON format.
# author: Sajjad Khawari
# usage: python predict.py 
#        --model path/to/model.pt 
#        --source path/to/images 
#        --out_dir results --conf 0.35 
#        --imgsz 1024 
#        --device cpu 
#        --save_json

# Library imports
import argparse
from pathlib import Path
import json
from ultralytics import YOLO

# Argument parsing function
def parse_args():
    parser = argparse.ArgumentParser(description="Run inference with YOLOv8 segmentation model")

    parser.add_argument("--model", type=str, required=True, help="Path to trained model (.pt)")
    parser.add_argument("--source", type=str, required=True, help="Image file or directory")
    parser.add_argument("--out_dir", type=str, default="results", help="Output directory")
    parser.add_argument("--conf", type=float, default=0.35, help="Confidence threshold")
    parser.add_argument("--imgsz", type=int, default=1024, help="Image size")
    parser.add_argument("--device", type=str, default="cpu", help="cpu or cuda:0")
    parser.add_argument("--save_json", action="store_true", help="Save predictions as JSON")

    return parser.parse_args()

# Function to run inference using the YOLO model
def run_inference(args):
    model = YOLO(args.model)

    results = model.predict(
        source=args.source,
        conf=args.conf,
        imgsz=args.imgsz,
        device=args.device,
        save=True,
        project=args.out_dir,
        name="predictions",
        exist_ok=True
    )

    return results

# Function to save results in JSON format
def save_results_as_json(results, output_path):
    all_outputs = []

    for r in results:
        image_data = {
            "image": str(r.path),
            "detections": []
        }

        if r.boxes is None:
            continue

        for box in r.boxes:
            cls_id = int(box.cls.item())
            conf = float(box.conf.item())
            xyxy = box.xyxy.tolist()[0]

            image_data["detections"].append({
                "class_id": cls_id,
                "confidence": conf,
                "bbox": xyxy
            })

        all_outputs.append(image_data)

    with open(output_path, "w") as f:
        json.dump(all_outputs, f, indent=4)

# Main function to execute the script
def main():
    args = parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    results = run_inference(args)

    if args.save_json:
        json_path = out_dir / "predictions.json"
        save_results_as_json(results, json_path)
        print(f"[INFO] JSON saved to {json_path}")

    print("[INFO] Inference completed.")


if __name__ == "__main__":
    main()