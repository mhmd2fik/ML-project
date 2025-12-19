"""
Color + Texture feature extraction combining:
- Color histograms (HSV)
- Local Binary Patterns (LBP)
"""

import cv2
import numpy as np
from skimage.feature import local_binary_pattern
from typing import List, Tuple, Optional


class ColorTextureExtractor:
    """
    Combined color and texture feature extractor.
    Produces fixed-length feature vectors from color histograms and LBP.
    """
    
    def __init__(
        self,
        color_bins: Tuple[int, int, int] = (32, 32, 32),
        lbp_radius: int = 3,
        lbp_n_points: int = 24,
        img_size: Tuple[int, int] = (128, 128)
    ):
        """
        Initialize Color+Texture extractor.
        
        Args:
            color_bins: Number of bins for H, S, V channels
            lbp_radius: Radius for LBP
            lbp_n_points: Number of points for LBP
            img_size: Expected input image size
        """
        self.color_bins = color_bins
        self.lbp_radius = lbp_radius
        self.lbp_n_points = lbp_n_points
        self.img_size = img_size
        self._feature_length = None
    
    def _extract_color_histogram(self, img: np.ndarray) -> np.ndarray:
        """Extract HSV color histogram features."""
        # Convert to HSV
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        
        # Calculate histogram for each channel
        hist_h = cv2.calcHist([hsv], [0], None, [self.color_bins[0]], [0, 180])
        hist_s = cv2.calcHist([hsv], [1], None, [self.color_bins[1]], [0, 256])
        hist_v = cv2.calcHist([hsv], [2], None, [self.color_bins[2]], [0, 256])
        
        # Normalize histograms
        hist_h = cv2.normalize(hist_h, hist_h).flatten()
        hist_s = cv2.normalize(hist_s, hist_s).flatten()
        hist_v = cv2.normalize(hist_v, hist_v).flatten()
        
        return np.concatenate([hist_h, hist_s, hist_v])
    
    def _extract_lbp(self, img: np.ndarray) -> np.ndarray:
        """Extract Local Binary Pattern features."""
        # Convert to grayscale
        if len(img.shape) == 3:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        else:
            gray = img
        
        # Compute LBP
        lbp = local_binary_pattern(
            gray,
            P=self.lbp_n_points,
            R=self.lbp_radius,
            method='uniform'
        )
        
        # Compute histogram of LBP
        n_bins = self.lbp_n_points + 2  # uniform LBP has P+2 patterns
        hist, _ = np.histogram(
            lbp.ravel(),
            bins=n_bins,
            range=(0, n_bins),
            density=True
        )
        
        return hist.astype(np.float32)
    
    def _extract_texture_stats(self, img: np.ndarray) -> np.ndarray:
        """Extract enhanced texture statistics."""
        if len(img.shape) == 3:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        else:
            gray = img
        
        gray = gray.astype(np.float32)
        
        # Basic statistics
        mean = np.mean(gray)
        std = np.std(gray)
        skewness = np.mean(((gray - mean) / (std + 1e-7)) ** 3)
        kurtosis = np.mean(((gray - mean) / (std + 1e-7)) ** 4) - 3
        
        # Gradient magnitude statistics
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        gradient_mag = np.sqrt(gx**2 + gy**2)
        
        grad_mean = np.mean(gradient_mag)
        grad_std = np.std(gradient_mag)
        grad_max = np.max(gradient_mag)
        
        # Laplacian for edge density
        laplacian = cv2.Laplacian(gray, cv2.CV_32F)
        lap_var = np.var(laplacian)
        
        # Energy and entropy
        hist, _ = np.histogram(gray.ravel(), bins=32, range=(0, 255), density=True)
        energy = np.sum(hist ** 2)
        entropy = -np.sum(hist * np.log2(hist + 1e-7))
        
        return np.array([
            mean/255, std/255, skewness/10, kurtosis/10,
            grad_mean/255, grad_std/255, grad_max/255,
            lap_var/10000, energy, entropy/10
        ], dtype=np.float32)
    
    def _extract_color_moments(self, img: np.ndarray) -> np.ndarray:
        """Extract color moments (mean, std, skewness) for each channel."""
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        moments = []
        
        for i in range(3):
            channel = hsv[:, :, i].astype(np.float32)
            mean = np.mean(channel)
            std = np.std(channel)
            skewness = np.mean(((channel - mean) / (std + 1e-7)) ** 3)
            moments.extend([mean/255, std/255, skewness/10])
        
        return np.array(moments, dtype=np.float32)
    
    def _preprocess(self, img: np.ndarray) -> np.ndarray:
        """Preprocess image."""
        if img.shape[:2] != self.img_size[::-1]:
            img = cv2.resize(img, self.img_size)
        
        if img.dtype != np.uint8:
            img = (img * 255).astype(np.uint8)
        
        return img
    
    def extract(self, img: np.ndarray) -> np.ndarray:
        """
        Extract combined color and texture features.
        
        Args:
            img: Input BGR image
        
        Returns:
            1D feature vector
        """
        img = self._preprocess(img)
        
        # Extract all features
        color_hist = self._extract_color_histogram(img)
        color_moments = self._extract_color_moments(img)
        lbp_hist = self._extract_lbp(img)
        texture_stats = self._extract_texture_stats(img)
        
        # Concatenate all features
        features = np.concatenate([color_hist, color_moments, lbp_hist, texture_stats])
        
        if self._feature_length is None:
            self._feature_length = len(features)
        
        return features.astype(np.float32)
    
    def extract_batch(self, images: List[np.ndarray]) -> np.ndarray:
        """
        Extract features from multiple images.
        
        Args:
            images: List of input images
        
        Returns:
            2D array of shape (n_samples, n_features)
        """
        features = [self.extract(img) for img in images]
        return np.array(features)
    
    @property
    def feature_length(self) -> Optional[int]:
        """Return the length of feature vectors."""
        return self._feature_length
    
    def get_config(self) -> dict:
        """Return extractor configuration for saving."""
        return {
            'type': 'color_texture',
            'color_bins': self.color_bins,
            'lbp_radius': self.lbp_radius,
            'lbp_n_points': self.lbp_n_points,
            'img_size': self.img_size
        }
