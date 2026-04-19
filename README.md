# Ascaris Embryo AI

AI-assisted instance segmentation and developmental stage classification of *Ascaris suum* embryogenesis microscopy images.

---

## Overview

This project provides a deep learning-based tool for analyzing microscopy images of *Ascaris suum* eggs.  
Using a YOLOv8 segmentation model, the system automatically detects individual eggs, segments their shapes, and assigns them to developmental stages.

The tool is designed for:
- annotation support
- exploratory data analysis
- preliminary quantitative evaluation

It is not intended as a fully automated biological ground truth system.

---

## Features

- Automatic detection of individual eggs  
- Instance segmentation using polygon masks  
- Multi-class developmental stage classification  
- Batch processing of image folders  
- Class-wise counting and summary statistics  
- Export of results for further analysis  

---

## Developmental Stages

The model predicts the following classes:

- L3 alive  
- L3 dead  
- L3 hatched  
- 1 cell stage  
- 2 cell stage  
- 3 cell stage  
- 4 cell stage  
- '>4 cell stage'  
- Bean shaped stage  
- Pre-larvae stage  

---

## Installation

Create an environment and install dependencies:

```bash
pip install -r requirements.txt
```

---

## Usage

### Run prediction on images

```bash
python scripts/predict.py \
  --model model/segmentationAndClassification_wormEggs.pt \
  --source examples/input \
  --out_dir results \
  --conf 0.35
```

This will:
- Generate segmented images with predicted labels
- Save prediction outputs to the results/ directory

### Generate summary statistics

```bash
python scripts/summarize.py \
  --pred_dir results
```

This will:
- Count instances per class
- Generate a CSV summary

---

## Output

The pipeline produces:
- Images with segmentation masks and class labels
- Prediction results (per image)
- Class distribution summary (CSV)

---

## Limitations

- Some developmental stages are visually very similar and may be difficult to distinguish
- Transitional stages can lead to ambiguous predictions
- Model performance depends on annotation quality

For high-precision biological analysis, manual review is recommended.

---

## Future Improvements

- Expert-reviewed annotations (e.g. by biologists)
- Improved class definitions or reduced class granularity
- Larger and more balanced datasets
- Integration into annotation tools

---

## Author

- Sajjad Khawari  
- Master of Science Bioinformatic
- Freie Universität Berlin
- Email: s.khawari@fu-berlin.de

---

## Project Context

- This project is part of the Nostra-Omics initiative:

- https://nostra-omics.com/

---

## License

MIT License

