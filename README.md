# Construction Site PPE Detection

Object-detection web application built for **Lab Assignment 2 — Deep Learning (L3) [WTI.SIE.IN.7018]**,
VIZJA University.

Upload a construction-site photograph and the application detects people, personal protective
equipment (helmet, vest, gloves, boots, goggles) and missing-PPE violations, drawing bounding boxes
with class labels and confidence scores.

**Live application:** <https://construction-ppe-detection-ajmajc4fgdr4ccq4soukts.streamlit.app/>

## Model

| | |
|---|---|
| Base checkpoint | YOLO11 Nano (`yolo11n.pt`), pretrained on COCO (80 classes) |
| Fine-tuned on | [Ultralytics Construction-PPE](https://docs.ultralytics.com/datasets/detect/construction-ppe/) (CC BY 4.0) |
| Classes | 12 — helmet, gloves, vest, boots, goggles, Person, no_helmet, no_goggle, no_gloves, no_boots, forklift, no_vest |
| Weights used | `best.pt` (fine-tuned) — **not** the original `yolo11n.pt` |

### Training configuration

| Parameter | Value |
|---|---|
| Epochs | 30 |
| Image size | 640 × 640 |
| Batch size | 16 |
| Seed | 42 |
| Hardware | NVIDIA Tesla T4 (Google Colab) |
| Training time | 11.5 minutes |

### Results on the held-out test split

| Metric | Value |
|---|---|
| Precision | 0.8469 |
| Recall | 0.6917 |
| F1-score | 0.7615 |
| mAP@0.5 | 0.7509 |
| mAP@0.5:0.95 | 0.5358 |
| Model size | 5.48 MB |

The official Construction-PPE release ships `train` (800) and `val` (200) splits only. A held-out
test set of 100 images was carved out of the validation images and never used for training,
fine-tuning or checkpoint selection.

## Application features

- image upload (JPG, PNG, BMP, WEBP)
- detection with the fine-tuned model, bounding boxes, labels and confidence scores
- adjustable confidence and IoU thresholds and inference resolution
- object counts split into PPE present and PPE violations
- per-class object counts
- download of the annotated output image

## Running locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

`best.pt` must sit next to `app.py`.

## Deployment

Deployed on [Streamlit Community Cloud](https://share.streamlit.io) from this repository.

## Acknowledgements

- Ultralytics YOLO11 — <https://docs.ultralytics.com/models/yolo11/>
- Construction-PPE dataset (CC BY 4.0) — <https://docs.ultralytics.com/datasets/detect/construction-ppe/>
- Streamlit — <https://streamlit.io>

The dataset is released under CC BY 4.0, which is separate from the Ultralytics software and model
licence (AGPL-3.0).
