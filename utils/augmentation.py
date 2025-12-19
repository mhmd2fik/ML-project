"""
Data augmentation utilities for the Material Stream Identification System.
Applies various transformations to increase training data by at least 30%.
"""

import cv2
import numpy as np
from typing import List, Tuple
import random


def rotate_image(img: np.ndarray, angle: float) -> np.ndarray:
    """Rotate image by given angle (degrees)."""
    h, w = img.shape[:2]
    center = (w // 2, h // 2)
    matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    return cv2.warpAffine(img, matrix, (w, h), borderMode=cv2.BORDER_REFLECT)


def horizontal_flip(img: np.ndarray) -> np.ndarray:
    """Flip image horizontally."""
    return cv2.flip(img, 1)


def scale_image(img: np.ndarray, scale_factor: float) -> np.ndarray:
    """Scale image (zoom in/out) while maintaining original size."""
    h, w = img.shape[:2]
    new_h, new_w = int(h * scale_factor), int(w * scale_factor)
    
    if scale_factor > 1.0:
        # Zoom in: resize larger then crop center
        scaled = cv2.resize(img, (new_w, new_h))
        start_y = (new_h - h) // 2
        start_x = (new_w - w) // 2
        return scaled[start_y:start_y+h, start_x:start_x+w]
    else:
        # Zoom out: resize smaller then pad
        scaled = cv2.resize(img, (new_w, new_h))
        result = np.zeros_like(img)
        start_y = (h - new_h) // 2
        start_x = (w - new_w) // 2
        result[start_y:start_y+new_h, start_x:start_x+new_w] = scaled
        return result


def adjust_brightness_contrast(
    img: np.ndarray,
    brightness: float = 0.0,
    contrast: float = 1.0
) -> np.ndarray:
    """
    Adjust brightness and contrast.
    
    Args:
        img: Input image
        brightness: Brightness adjustment (-1.0 to 1.0)
        contrast: Contrast multiplier (0.5 to 2.0)
    """
    result = img.astype(np.float32)
    result = result * contrast + brightness * 255
    return np.clip(result, 0, 255).astype(np.uint8)


def add_gaussian_noise(img: np.ndarray, sigma: float = 10.0) -> np.ndarray:
    """Add Gaussian noise to image."""
    noise = np.random.normal(0, sigma, img.shape).astype(np.float32)
    noisy = img.astype(np.float32) + noise
    return np.clip(noisy, 0, 255).astype(np.uint8)


def color_jitter(img: np.ndarray) -> np.ndarray:
    """Apply random color jittering in HSV space."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
    
    # Hue shift
    hsv[:, :, 0] = (hsv[:, :, 0] + random.uniform(-10, 10)) % 180
    # Saturation scale
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * random.uniform(0.8, 1.2), 0, 255)
    # Value scale
    hsv[:, :, 2] = np.clip(hsv[:, :, 2] * random.uniform(0.8, 1.2), 0, 255)
    
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)


def gaussian_blur(img: np.ndarray, ksize: int = 3) -> np.ndarray:
    """Apply slight Gaussian blur."""
    return cv2.GaussianBlur(img, (ksize, ksize), 0)


def augment_image(img: np.ndarray) -> List[np.ndarray]:
    """
    Apply random augmentations to a single image.
    Returns list of augmented images (original + augmented versions).
    """
    augmented = []
    
    # Rotation (±20 degrees)
    angle = random.uniform(-20, 20)
    augmented.append(rotate_image(img, angle))
    
    # Horizontal flip
    augmented.append(horizontal_flip(img))
    
    # Scaling (0.8 to 1.2)
    scale = random.uniform(0.8, 1.2)
    augmented.append(scale_image(img, scale))
    
    # Brightness & contrast adjustment
    brightness = random.uniform(-0.25, 0.25)
    contrast = random.uniform(0.75, 1.25)
    augmented.append(adjust_brightness_contrast(img, brightness, contrast))
    
    # Color jitter
    augmented.append(color_jitter(img))
    
    # Gaussian noise
    sigma = random.uniform(5, 20)
    augmented.append(add_gaussian_noise(img, sigma))
    
    # Combined augmentation (rotation + brightness)
    combined = rotate_image(img, random.uniform(-15, 15))
    combined = adjust_brightness_contrast(combined, random.uniform(-0.15, 0.15), random.uniform(0.85, 1.15))
    augmented.append(combined)
    
    return augmented


def augment_dataset(
    images: List[np.ndarray],
    labels: List[int],
    augmentation_factor: float = 0.35
) -> Tuple[List[np.ndarray], List[int]]:
    """
    Augment the training dataset to increase samples by at least 30%.
    
    Args:
        images: List of training images
        labels: List of corresponding labels
        augmentation_factor: Target increase ratio (0.35 = 35% more samples)
    
    Returns:
        Tuple of (augmented_images, augmented_labels) including originals
    """
    augmented_images = list(images)
    augmented_labels = list(labels)
    
    target_new_samples = int(len(images) * augmentation_factor)
    samples_per_image = max(1, target_new_samples // len(images) + 1)
    
    indices = list(range(len(images)))
    random.shuffle(indices)
    
    new_samples_added = 0
    idx = 0
    
    while new_samples_added < target_new_samples:
        i = indices[idx % len(indices)]
        img = images[i]
        label = labels[i]
        
        # Get augmented versions
        aug_imgs = augment_image(img)
        
        # Add one random augmented image
        if aug_imgs:
            aug_img = random.choice(aug_imgs)
            augmented_images.append(aug_img)
            augmented_labels.append(label)
            new_samples_added += 1
        
        idx += 1
    
    print(f"Augmentation: {len(images)} -> {len(augmented_images)} images "
          f"(+{new_samples_added} = +{100*new_samples_added/len(images):.1f}%)")
    
    return augmented_images, augmented_labels
