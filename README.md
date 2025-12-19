<<<<<<< HEAD
# Material Stream Identification System (MSI)

A classical ML-based image classification system for waste material identification using feature extraction + SVM + k-NN.

## Features

- **Classical ML Only**: No deep learning/CNNs - uses HOG and Color+Texture features
- **Dual Classifiers**: SVM and k-NN with hyperparameter tuning
- **Unknown Class Handling**: Confidence-based rejection mechanism
- **Data Augmentation**: 35%+ training data increase
- **Real-time Camera App**: Live classification with OpenCV

## Project Structure

```
project/
├── dataset/              # Image dataset (6 classes)
│   ├── cardboard/
│   ├── glass/
│   ├── metal/
│   ├── paper/
│   ├── plastic/
│   └── trash/
├── features/             # Feature extraction
│   ├── hog.py           # HOG features
│   └── color_texture.py # Color histogram + LBP
├── models/               # Classifiers
│   ├── train_svm.py     # SVM classifier
│   ├── train_knn.py     # k-NN classifier
│   └── evaluate.py      # Evaluation metrics
├── realtime/             # Camera application
│   └── camera_app.py
├── utils/                # Utilities
│   ├── preprocessing.py # Data loading/splitting
│   └── augmentation.py  # Data augmentation
├── saved_models/         # Trained models (generated)
├── report/               # Evaluation reports (generated)
├── train.py              # Main training script
├── requirements.txt
└── README.md
```

## Installation

```bash
pip install -r requirements.txt
```

## Usage

### 1. Training

Train all models (SVM + k-NN with both feature types):

```bash
python train.py --data dataset --output saved_models --report report
```

Skip hyperparameter tuning for faster training:

```bash
python train.py --no-tune
```

### 2. Real-time Camera Application

Run with default settings (SVM + HOG):

```bash
python realtime/camera_app.py
```

With custom options:

```bash
python realtime/camera_app.py --model saved_models/svm_hog.joblib --extractor saved_models/hog_config.joblib --model-type svm --feature-type hog --camera 0
```

**Camera Controls:**
- `q` - Quit
- `s` - Save current frame

## Classes

| ID | Class     |
|----|-----------|
| 0  | Cardboard |
| 1  | Glass     |
| 2  | Metal     |
| 3  | Paper     |
| 4  | Plastic   |
| 5  | Trash     |
| 6  | Unknown   |

## Feature Extraction Methods

### HOG (Histogram of Oriented Gradients)
- Gradient-based shape features
- 9 orientations, 8x8 pixels per cell
- Fixed-length vector output

### Color + Texture
- HSV color histograms (8 bins per channel)
- Local Binary Patterns (LBP)
- Texture statistics (gradient magnitude)

## Unknown Class Handling

The system rejects predictions as "Unknown" when:
- **SVM**: Confidence probability < 0.5
- **k-NN**: Average neighbor distance > 1.5× training mean
- **Quality**: Image blur (Laplacian variance) < threshold

## Model Evaluation

Metrics computed:
- Accuracy, Precision, Recall, F1-Score
- Confusion Matrix (6 classes)
- Per-class classification report

### Results Summary

| Model | Validation Acc | Test Acc |
|-------|---------------|----------|
| SVM + Color+Texture | 77.24% | **80.75%** |
| SVM + HOG | 71.49% | - |
| k-NN + Color+Texture | 73.91% | - |
| k-NN + HOG | 50.36% | - |

Best model: **SVM + Color+Texture** with 80.75% test accuracy

## Technical Details

- **Image Size**: 128×128 pixels
- **Dataset Split**: 70% train / 15% val / 15% test
- **Augmentation**: Rotation, flip, scale, brightness, noise (+35%)
- **Scaling**: StandardScaler (fit on training only)
>>>>>>> 2c249e4 (first commit)
=======
# Material Stream Identification System (MSI)

A classical ML-based image classification system for waste material identification using feature extraction + SVM + k-NN.

## Features

- **Classical ML Only**: No deep learning/CNNs - uses HOG and Color+Texture features
- **Dual Classifiers**: SVM and k-NN with hyperparameter tuning
- **Unknown Class Handling**: Confidence-based rejection mechanism
- **Data Augmentation**: 35%+ training data increase
- **Real-time Camera App**: Live classification with OpenCV

## Project Structure

```
project/
├── dataset/              # Image dataset (6 classes)
│   ├── cardboard/
│   ├── glass/
│   ├── metal/
│   ├── paper/
│   ├── plastic/
│   └── trash/
├── features/             # Feature extraction
│   ├── hog.py           # HOG features
│   └── color_texture.py # Color histogram + LBP
├── models/               # Classifiers
│   ├── train_svm.py     # SVM classifier
│   ├── train_knn.py     # k-NN classifier
│   └── evaluate.py      # Evaluation metrics
├── realtime/             # Camera application
│   └── camera_app.py
├── utils/                # Utilities
│   ├── preprocessing.py # Data loading/splitting
│   └── augmentation.py  # Data augmentation
├── saved_models/         # Trained models (generated)
├── report/               # Evaluation reports (generated)
├── train.py              # Main training script
├── requirements.txt
└── README.md
```

## Installation

```bash
pip install -r requirements.txt
```

## Usage

### 1. Training

Train all models (SVM + k-NN with both feature types):

```bash
python train.py --data dataset --output saved_models --report report
```

Skip hyperparameter tuning for faster training:

```bash
python train.py --no-tune
```

### 2. Real-time Camera Application

Run with default settings (SVM + HOG):

```bash
python realtime/camera_app.py
```

With custom options:

```bash
python realtime/camera_app.py --model saved_models/svm_hog.joblib --extractor saved_models/hog_config.joblib --model-type svm --feature-type hog --camera 0
```

**Camera Controls:**
- `q` - Quit
- `s` - Save current frame

## Classes

| ID | Class     |
|----|-----------|
| 0  | Cardboard |
| 1  | Glass     |
| 2  | Metal     |
| 3  | Paper     |
| 4  | Plastic   |
| 5  | Trash     |
| 6  | Unknown   |

## Feature Extraction Methods

### HOG (Histogram of Oriented Gradients)
- Gradient-based shape features
- 9 orientations, 8x8 pixels per cell
- Fixed-length vector output

### Color + Texture
- HSV color histograms (8 bins per channel)
- Local Binary Patterns (LBP)
- Texture statistics (gradient magnitude)

## Unknown Class Handling

The system rejects predictions as "Unknown" when:
- **SVM**: Confidence probability < 0.5
- **k-NN**: Average neighbor distance > 1.5× training mean
- **Quality**: Image blur (Laplacian variance) < threshold

## Model Evaluation

Metrics computed:
- Accuracy, Precision, Recall, F1-Score
- Confusion Matrix (6 classes)
- Per-class classification report

### Results Summary

| Model | Validation Acc | Test Acc |
|-------|---------------|----------|
| SVM + Color+Texture | 77.24% | **80.75%** |
| SVM + HOG | 71.49% | - |
| k-NN + Color+Texture | 73.91% | - |
| k-NN + HOG | 50.36% | - |

Best model: **SVM + Color+Texture** with 80.75% test accuracy

## Technical Details

- **Image Size**: 128×128 pixels
- **Dataset Split**: 70% train / 15% val / 15% test
- **Augmentation**: Rotation, flip, scale, brightness, noise (+35%)
- **Scaling**: StandardScaler (fit on training only)
>>>>>>> c3f31e4 (Initial commit)
