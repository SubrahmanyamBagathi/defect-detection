---
title: Surface Defect Detection
emoji: 🔬
colorFrom: blue
colorTo: red
sdk: gradio
sdk_version: 4.19.2
app_file: app.py
pinned: false
python_version: 3.10.13
---

# 🔬 Surface Defect Detection System

Detects 6 types of steel surface defects using ResNet50 + Grad-CAM visualization.

## Features
- 99.18% validation accuracy
- Grad-CAM heatmap showing WHERE the model detected the defect
- 6 defect types: Crazing, Inclusion, Patches, Pitted Surface, Rolled-in Scale, Scratches

## Tech Stack
PyTorch · ResNet50 · Transfer Learning · Grad-CAM · Gradio

## Local Setup
```bash
git clone https://huggingface.co/spaces/subrahmanyam000/defect-detection
pip install -r requirements.txt
python app.py
```