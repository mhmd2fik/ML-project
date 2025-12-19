"""
HOG (Histogram of Oriented Gradients) feature extraction.
Extracts gradient-based shape features from images.
"""

import cv2
import numpy as np
from skimage.feature import hog
from typing import List, Tuple, Optional


class HOGExtractor:
    """
    HOG feature extractor for image classification.
    Produces fixed-length feature vectors based on gradient orientations.
    """
    
    def __init__(
        self,
        orientations: int = 9,
        pixels_per_cell: Tuple[int, int] = (8, 8),
        cells_per_block: Tuple[int, int] = (2, 2),
        block_norm: str = 'L2-Hys',
        img_size: Tuple[int, int] = (128, 128)
    ):
        """
        Initialize HOG extractor.
        
        Args:
            orientations: Number of orientation bins
            pixels_per_cell: Size of a cell in pixels
            cells_per_block: Number of cells in each block
            block_norm: Block normalization method
            img_size: Expected input image size
        """
        self.orientations = orientations
        self.pixels_per_cell = pixels_per_cell
        self.cells_per_block = cells_per_block
        self.block_norm = block_norm
        self.img_size = img_size
        self._feature_length = None
    
    def _to_grayscale(self, img: np.ndarray) -> np.ndarray:
        """Convert image to grayscale if needed."""
        if len(img.shape) == 3:
            return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        return img
    
    def _preprocess(self, img: np.ndarray) -> np.ndarray:
        """Preprocess image for HOG extraction."""
        # Resize if needed
        if img.shape[:2] != self.img_size[::-1]:
            img = cv2.resize(img, self.img_size)
        
        # Convert to grayscale
        gray = self._to_grayscale(img)
        
        # Normalize to [0, 1] if not already
        if gray.dtype == np.uint8:
            gray = gray.astype(np.float32) / 255.0
        
        return gray
    
    def extract(self, img: np.ndarray) -> np.ndarray:
        """
        Extract HOG features from a single image.
        
        Args:
            img: Input image (BGR or grayscale)
        
        Returns:
            1D feature vector
        """
        gray = self._preprocess(img)
        
        features = hog(
            gray,
            orientations=self.orientations,
            pixels_per_cell=self.pixels_per_cell,
            cells_per_block=self.cells_per_block,
            block_norm=self.block_norm,
            feature_vector=True
        )
        
        if self._feature_length is None:
            self._feature_length = len(features)
        
        return features.astype(np.float32)
    
    def extract_batch(self, images: List[np.ndarray]) -> np.ndarray:
        """
        Extract HOG features from multiple images.
        
        Args:
            images: List of input images
        
        Returns:
            2D array of shape (n_samples, n_features)
        """
        features = [self.extract(img) for img in images]
        return np.array(features)
    
    @property
    def feature_length(self) -> Optional[int]:
        """Return the length of feature vectors (available after first extraction)."""
        return self._feature_length
    
    def get_config(self) -> dict:
        """Return extractor configuration for saving."""
        return {
            'type': 'hog',
            'orientations': self.orientations,
            'pixels_per_cell': self.pixels_per_cell,
            'cells_per_block': self.cells_per_block,
            'block_norm': self.block_norm,
            'img_size': self.img_size
        }
