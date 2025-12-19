"""
Preprocessing utilities for the Material Stream Identification System.
Handles image loading, resizing, normalization, and dataset splitting.
"""

import os
import cv2
import numpy as np
from sklearn.model_selection import train_test_split
from typing import Tuple, List, Dict

# Class labels mapping
CLASS_LABELS = {
    'cardboard': 0,
    'glass': 1,
    'metal': 2,
    'paper': 3,
    'plastic': 4,
    'trash': 5
}

LABEL_NAMES = {v: k for k, v in CLASS_LABELS.items()}
LABEL_NAMES[6] = 'unknown'

# Default image size
IMG_SIZE = (128, 128)


def load_image(path: str, size: Tuple[int, int] = IMG_SIZE) -> np.ndarray:
    """Load and resize a single image."""
    img = cv2.imread(path)
    if img is None:
        raise ValueError(f"Could not load image: {path}")
    img = cv2.resize(img, size)
    return img


def normalize_image(img: np.ndarray) -> np.ndarray:
    """Normalize pixel values to [0, 1] range."""
    return img.astype(np.float32) / 255.0


def to_grayscale(img: np.ndarray) -> np.ndarray:
    """Convert BGR image to grayscale."""
    if len(img.shape) == 3:
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img


def load_dataset(data_dir: str, size: Tuple[int, int] = IMG_SIZE) -> Tuple[List[np.ndarray], List[int]]:
    """
    Load all images from the dataset directory.
    
    Args:
        data_dir: Path to dataset root containing class folders
        size: Target image size (width, height)
    
    Returns:
        images: List of loaded images
        labels: List of corresponding class labels
    """
    images = []
    labels = []
    
    for class_name, class_id in CLASS_LABELS.items():
        class_dir = os.path.join(data_dir, class_name)
        if not os.path.exists(class_dir):
            print(f"Warning: Directory not found: {class_dir}")
            continue
        
        for filename in os.listdir(class_dir):
            if filename.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                filepath = os.path.join(class_dir, filename)
                try:
                    img = load_image(filepath, size)
                    images.append(img)
                    labels.append(class_id)
                except Exception as e:
                    print(f"Error loading {filepath}: {e}")
    
    print(f"Loaded {len(images)} images from {len(CLASS_LABELS)} classes")
    return images, labels


def split_dataset(
    images: List[np.ndarray],
    labels: List[int],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    random_state: int = 42
) -> Dict[str, Tuple[List[np.ndarray], List[int]]]:
    """
    Split dataset into training, validation, and test sets.
    
    Args:
        images: List of images
        labels: List of labels
        train_ratio: Proportion for training (default 70%)
        val_ratio: Proportion for validation (default 15%)
        test_ratio: Proportion for testing (default 15%)
        random_state: Random seed for reproducibility
    
    Returns:
        Dictionary with 'train', 'val', 'test' keys containing (images, labels) tuples
    """
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, "Ratios must sum to 1"
    
    # First split: separate test set
    X_temp, X_test, y_temp, y_test = train_test_split(
        images, labels,
        test_size=test_ratio,
        random_state=random_state,
        stratify=labels
    )
    
    # Second split: separate train and validation from remaining
    val_adjusted_ratio = val_ratio / (train_ratio + val_ratio)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp,
        test_size=val_adjusted_ratio,
        random_state=random_state,
        stratify=y_temp
    )
    
    print(f"Dataset split: Train={len(X_train)}, Val={len(X_val)}, Test={len(X_test)}")
    
    return {
        'train': (X_train, y_train),
        'val': (X_val, y_val),
        'test': (X_test, y_test)
    }


def check_image_quality(img: np.ndarray, blur_threshold: float = 100.0) -> bool:
    """
    Check if image quality is acceptable (not too blurry).
    Uses Laplacian variance as blur metric.
    
    Args:
        img: Input image
        blur_threshold: Minimum variance threshold (lower = more blurry)
    
    Returns:
        True if image quality is acceptable, False otherwise
    """
    gray = to_grayscale(img) if len(img.shape) == 3 else img
    if gray.dtype != np.uint8:
        gray = (gray * 255).astype(np.uint8)
    
    laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
    return laplacian_var >= blur_threshold
