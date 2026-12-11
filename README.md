# 🚦 Traffic Sign Classification with Machine Learning and Deep Learning

### Intelligent Traffic Sign Recognition Using Computer Vision

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)
![Keras](https://img.shields.io/badge/Keras-D00000?style=for-the-badge&logo=keras&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?style=for-the-badge&logo=jupyter&logoColor=white)

![Classes](https://img.shields.io/badge/Classes-43-blue)
![Accuracy](https://img.shields.io/badge/Test_Accuracy-91.8%25-green)
![F1](https://img.shields.io/badge/Macro_F1-89.2%25-green)
![Status](https://img.shields.io/badge/Status-Research_Prototype-orange)

---

## 📌 Project Overview

An end-to-end computer vision project that classifies cropped traffic sign images into 43 categories using the German Traffic Sign Recognition Benchmark (GTSRB). It combines classical machine learning and convolutional neural networks with data-quality auditing, leakage-controlled evaluation, error analysis and reusable image inference.

Developed as part of the **DataMites Data Science Capstone — PRAICP-1002-TrafSignDetc**.

## 🎯 Objectives

- Build a reproducible image classification pipeline.
- Investigate data quality, duplicates and potential leakage.
- Compare HOG-based machine learning with CNN architectures.
- Select the best model using validation Macro F1.
- Evaluate generalization using the leakage-filtered official test set.
- Predict supported traffic sign classes from new cropped images.

## 📊 Experimental Results

| Metric | Selected Basic CNN |
|---|---:|
| Test accuracy | **91.8%** |
| Test Macro F1 | **89.2%** |
| Test Weighted F1 | **91.7%** |
| Test balanced accuracy | **88.6%** |
| Validation Macro F1 | 99.1% |
| Evaluated test images | 11,012 |

### Model comparison

| Model | Validation Macro F1 | Test Macro F1 |
|---|---:|---:|
| HOG + Logistic Regression | 0.973 | Not evaluated |
| **Basic CNN (selected)** | **0.991** | **0.892** |
| CNN with augmentation and regularization | Not supplied | Not evaluated |

Model selection was based exclusively on validation Macro F1. The enhanced CNN did not converge in the reported run, so its results do not establish whether augmentation improves performance.

> The validation-to-test Macro F1 gap is 9.9 percentage points. Use the held-out test results when describing measured performance, rather than the higher validation score. These results are not a guarantee of performance on arbitrary photographs.

## 🗂️ Dataset

**German Traffic Sign Recognition Benchmark (GTSRB)** — 43 traffic sign categories.

[Download the project dataset archive](https://d3ilbtxij3aepc.cloudfront.net/projects/AI-Capstone-Projects/PRAICP-1002-TrafSignDetc.zip)

| Component | Description |
|---|---|
| `Train/`, `train/` | Identical training copies, organized into 43 class folders |
| `Test/`, `test/` | Official test images |
| `Meta/`, `meta/` | Reference images, excluded from training |
| `Train.csv`, `Test.csv`, `Meta.csv` | Image paths and class IDs |
| Official test images | 12,630 |
| Removed by leakage guard | 1,610 |
| Final test images | 11,012 (reported) |

Labels are read from the CSV files. The original dataset is not bundled with this README.

**Count reconciliation:** The supplied figures contain an unresolved eight-image discrepancy: 12,630 − 1,610 = 11,020, rather than 11,012 (an eight-image difference). Verify the final cleaning and partition manifests before publishing definitive exclusion counts.

## 🏗️ System Architecture

```mermaid
flowchart TD
    A[Dataset and label CSVs] --> B[Data-quality audit]
    B --> C[Duplicate grouping and leakage guard]
    C --> D[Train and validation partitions]
    D --> E[Image preprocessing]
    E --> F[HOG + Logistic Regression]
    E --> G[Basic CNN]
    E --> H[Enhanced CNN]
    F --> I[Validation Macro F1 comparison]
    G --> I
    H --> I
    I --> J[Selected model]
    J --> K[Filtered test evaluation]
    J --> L[Model export and inference]
    K --> M[Error and confidence analysis]
```

## 🔍 Data Analysis and Preprocessing

The notebook investigates corrupted files, duplicate images, class representation, unusual resolutions and potential overlap between partitions.

- **Exact duplicates:** retain one copy when labels agree; remove conflicting copies.
- **Near duplicates:** group using difference hashing rather than automatically deleting similar images.
- **Partitioning:** stratified, group-aware train/validation split; official test images are filtered by the leakage guard.
- **Preprocessing:** EXIF orientation correction, transparency compositing on white, aspect-ratio-preserving letterboxing to 64 × 64, and normalization to [0, 1].
- **Consistency:** training and inference use the same preprocessing function.

## 🧠 Model Development

### 1. Classical machine learning baseline

Histogram of Oriented Gradients (HOG) extracts shape and edge features, followed by scaling and Logistic Regression classification.

### 2. Basic CNN — selected model

```mermaid
flowchart LR
    A[64x64 RGB image] --> B[Three convolution blocks]
    B --> C[Global average pooling]
    C --> D[43-class softmax]
```

### 3. Enhanced CNN

Investigates data augmentation, dropout, learning-rate scheduling and class weighting. Further training is required to assess its effectiveness because the reported run ended before convergence was established.

## 🔬 Error Analysis and Key Findings

| Image characteristic | Incorrect predictions | Correct predictions |
|---|---:|---:|
| Low resolution | 29.7% | 16.3% |
| Blur | 22.3% | 9.0% |

Low resolution and blur are associated with classification errors. These observations motivate future robustness experiments but do not establish causation.

The notebook also provides confusion matrices, per-class precision, recall and F1, and confidence-threshold analysis.

## 🎯 Prediction and Inference

```python
result = predict("path/to/cropped_traffic_sign.jpg")
print(result)
```

The predictor returns the sign name, confidence and top three alternatives. Predictions below the configured 0.60 threshold are marked uncertain.

An earlier run reported 92.7% coverage and 93.9% accuracy among accepted predictions at this threshold. These figures require re-verification against the final run. Confidence is not calibrated and does not reliably identify unrelated images.

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Deep learning | TensorFlow, Keras |
| Machine learning | Scikit-learn |
| Computer vision | OpenCV, HOG |
| Development | Jupyter Notebook, Google Colab |
| Model serialization | Keras, Joblib |

## 📁 Repository Structure

```text
PRAICP-1002-TrafSignDetc/
├── PRAICP-1002-TrafSignDetc.ipynb
├── README.md
├── requirements.txt
└── artifacts/                    # Generated by the notebook
    ├── traffic_sign_model.keras
    ├── traffic_sign_hog_pipeline.joblib
    ├── class_mapping.json
    ├── preprocessing_config.json
    ├── model_metrics.json
    ├── model_comparison.csv
    ├── training_history.csv
    ├── per_class_test_metrics.csv
    └── dataset_quality_summary.csv
```

## 💻 Getting Started

### Option 1 — Google Colab (recommended)

1. Open the notebook in Google Colab.
2. Select **Runtime → Change runtime type → GPU**.
3. Select **Runtime → Run all**. The notebook downloads the dataset if it is absent.
4. Use the final cell's file picker to classify a cropped traffic sign image.

Training may take several hours on a GPU; CPU execution is slower.

### Option 2 — Local environment

```bash
git clone https://github.com/YOUR_USERNAME/PRAICP-1002-TrafSignDetc.git
cd PRAICP-1002-TrafSignDetc
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter lab
```

On Windows, activate the environment with `.venv\Scripts\activate` instead.

Run the notebook sequentially. Set `USER_IMAGE_PATH` in the final prediction cell to classify a local image. For a smoke test, set the environment variable `TS_EPOCHS=2` before launching Jupyter; this is not a full training run.

See `requirements.txt` for dependencies. The supplied run reports Python 3.12, TensorFlow 2.22, Keras 3.16, scikit-learn 1.9.1 and OpenCV 5.0; verify these against the actual environment before pinning dependencies.

## 🌍 Potential Applications

- Traffic sign learning and educational tools.
- Computer vision research and benchmarking.
- Offline classification of cropped road-sign photographs.
- Research prototypes for intelligent transportation systems.

## ⚠️ Limitations and Responsible AI

- Recognizes 43 known categories from cropped images; does not detect signs in full street scenes.
- Not validated for driving, autonomous vehicles or other safety-critical use.
- Filtered test results are not directly comparable with standard GTSRB benchmarks.
- Near-duplicate detection is approximate; conflicting near-duplicate labels were flagged for review.
- One random seed and split were used; experimental variance remains unmeasured.
- Confidence scores are not calibrated and unknown-input rejection is unreliable.
- External generalization has not been established.

## 🔮 Future Enhancements

- [ ] Complete enhanced CNN training and controlled augmentation comparisons.
- [ ] Evaluate multiple random seeds and stronger group-aware splits.
- [ ] Improve robustness to blur, low resolution and lighting changes.
- [ ] Calibrate prediction confidence and evaluate unknown-input rejection.
- [ ] Investigate lightweight transfer learning architectures.
- [ ] Benchmark inference latency and model size.
- [ ] Develop a tested image-upload interface.
- [ ] Explore traffic sign detection in full street scenes as a separate task.

## 🎓 Skills Demonstrated

Computer Vision · Machine Learning · Deep Learning · CNNs · HOG · Logistic Regression · Data Quality · Image Preprocessing · Leakage Prevention · Model Selection · Error Analysis · Model Serialization · Reproducible AI Engineering

## 📚 Acknowledgements

- J. Stallkamp, M. Schlipsing, J. Salmen and C. Igel, *The German Traffic Sign Recognition Benchmark*, IJCNN 2011.
- DataMites — Data Science Capstone, PRAICP-1002-TrafSignDetc.

## 📜 Data Usage and License

This project is intended for educational, research and professional portfolio purposes. GTSRB is subject to its own dataset terms. No open-source software license is asserted here; confirm project-sharing and redistribution permissions before publishing restricted materials.

---

**Artificial Intelligence · Computer Vision · Intelligent Transportation Research**
