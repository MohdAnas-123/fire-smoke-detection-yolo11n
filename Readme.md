# 🔥 Fire & Smoke Detection using Fine-Tuned YOLO11n

A lightweight real-time fire and smoke detection system built by fine-tuning a pretrained **YOLO11n** model on the **D-Fire** dataset. The project is designed for edge AI deployment on resource-constrained devices such as Raspberry Pi with GPU/NPU accelerators.

---

## 📌 Project Overview

This project demonstrates an end-to-end object detection pipeline for detecting **fire** and **smoke** from surveillance camera images. The model was fine-tuned using transfer learning and evaluated using standard object detection metrics including Precision, Recall, mAP, and Confusion Matrix.

---

## 🚀 Features

- Fine-tuned pretrained **YOLO11n**
- Fire & Smoke detection
- D-Fire dataset
- Transfer Learning
- Evaluation on unseen test data
- Confusion Matrix & Performance Curves
- ONNX model export for edge deployment
- Ready for deployment on embedded devices

---

## 📂 Repository Structure

```
.
├── configs/
│   └── data.yaml
├── demo-predictions/
├── report/
│   └── Fire and Smoke Detection using Fine-Tuned YOLO11n.pdf
├── results/
│   ├── confusion_matrix.png
│   ├── confusion_matrix_normalized.png
│   ├── results.png
│   ├── BoxPR_curve.png
│   ├── BoxP_curve.png
│   ├── BoxR_curve.png
│   └── BoxF1_curve.png
├── weights/
│   ├── best.pt
│   └── best.onnx
└── fire_detection.ipynb
```

---

## 📊 Model Performance

| Metric | Score |
|---------|------:|
| Precision | **75.9%** |
| Recall | **66.9%** |
| mAP@50 | **74.2%** |
| mAP@50-95 | **42.8%** |

### Per-Class Performance

| Class | Precision | Recall | mAP@50 |
|--------|----------:|--------:|--------:|
| Smoke | 82.8% | 72.3% | 81.1% |
| Fire | 69.0% | 61.5% | 67.2% |

---

## 🛠️ Training Configuration

- Model: YOLO11n
- Dataset: D-Fire
- Epochs: 30
- Image Size: 640 × 640
- Batch Size: 32
- Optimizer: AdamW
- Framework: Ultralytics YOLO
- Hardware: NVIDIA Tesla T4 GPU

---

## 📈 Results

The repository includes:

- Training curves
- Precision-Recall Curve
- Precision Curve
- Recall Curve
- F1 Curve
- Confusion Matrix
- Normalized Confusion Matrix
- Demo prediction images

---

## 🚀 Running Inference

Install dependencies:

```bash
pip install ultralytics
```

Load the trained model:

```python
from ultralytics import YOLO

model = YOLO("weights/best.pt")
```

Run prediction:

```python
model.predict(
    source="image.jpg",
    conf=0.5,
    save=True
)
```

---

## 📊 Evaluate the Model

```python
model.val(data="configs/data.yaml")
```

---

## 📦 Export

The repository also includes an exported **ONNX** model for deployment on edge devices.

```python
model.export(format="onnx")
```

---

## 📄 Report

A detailed project report containing methodology, training configuration, evaluation metrics, and analysis is available in the **report** directory.

---

## 📚 Dataset

This project uses the **D-Fire** dataset for fire and smoke object detection.

> Note: The original D-Fire dataset provides train and test splits. A validation split was created from the training data during preprocessing for model training and evaluation.

---

## 💡 Future Improvements

- Real-time CCTV stream integration
- Raspberry Pi deployment
- TensorRT / OpenVINO optimization
- INT8 Quantization
- Alarm notification system
- Multi-camera monitoring

---

## 👨‍💻 Author

**Anas**  
B.Tech Computer Science Engineering
