"""
k-NN (k-Nearest Neighbors) training module.
Trains k-NN classifier with hyperparameter tuning.
"""

import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.preprocessing import MinMaxScaler
from sklearn.decomposition import PCA
from typing import Tuple, Dict, Any
import joblib
import os


class KNNClassifier:
    """
    k-NN classifier wrapper with training, prediction, and unknown rejection.
    Uses MinMaxScaler (better for distance-based methods) and optional PCA.
    """
    
    def __init__(
        self,
        n_neighbors: int = 7,
        weights: str = 'distance',
        metric: str = 'manhattan',
        distance_threshold: float = 1.5,
        use_pca: bool = False,
        pca_components: int = 50
    ):
        """
        Initialize k-NN classifier.
        
        Args:
            n_neighbors: Number of neighbors
            weights: Weight function ('uniform' or 'distance')
            metric: Distance metric
            distance_threshold: Threshold for unknown class rejection
            use_pca: Whether to apply PCA for dimensionality reduction
            pca_components: Number of PCA components
        """
        self.n_neighbors = n_neighbors
        self.weights = weights
        self.metric = metric
        self.distance_threshold = distance_threshold
        self.use_pca = use_pca
        self.pca_components = pca_components
        
        self.model = KNeighborsClassifier(
            n_neighbors=n_neighbors,
            weights=weights,
            metric=metric,
            n_jobs=1
        )
        self.scaler = MinMaxScaler()  # Better for k-NN than StandardScaler
        self.pca = PCA(n_components=pca_components) if use_pca else None
        self._is_fitted = False
        self._mean_train_distance = None
    
    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        tune_hyperparams: bool = True
    ) -> 'KNNClassifier':
        """
        Train the k-NN classifier.
        
        Args:
            X_train: Training features
            y_train: Training labels
            tune_hyperparams: Whether to perform grid search
        
        Returns:
            self
        """
        # Scale features with MinMaxScaler (better for distance-based methods)
        X_scaled = self.scaler.fit_transform(X_train)
        
        # Apply PCA if enabled
        if self.use_pca and self.pca is not None:
            n_components = min(self.pca_components, X_scaled.shape[1], X_scaled.shape[0])
            self.pca = PCA(n_components=n_components)
            X_scaled = self.pca.fit_transform(X_scaled)
            print(f"    PCA: {X_train.shape[1]} -> {X_scaled.shape[1]} features")
        
        if tune_hyperparams:
            print("    Performing k-NN hyperparameter tuning...")
            param_grid = {
                'n_neighbors': [3, 5, 7, 9, 11],
                'weights': ['uniform', 'distance'],
                'metric': ['euclidean', 'manhattan']
            }
            
            grid_search = GridSearchCV(
                KNeighborsClassifier(n_jobs=1),
                param_grid,
                cv=5,  # 5-fold CV for more stable results
                scoring='accuracy',
                n_jobs=1,
                verbose=0
            )
            grid_search.fit(X_scaled, y_train)
            
            print(f"    Best parameters: {grid_search.best_params_}")
            print(f"    Best CV score: {grid_search.best_score_:.4f}")
            
            self.model = grid_search.best_estimator_
            self.n_neighbors = grid_search.best_params_['n_neighbors']
            self.weights = grid_search.best_params_['weights']
            self.metric = grid_search.best_params_['metric']
        else:
            self.model.fit(X_scaled, y_train)
        
        # Calculate mean training distance for unknown rejection
        distances, _ = self.model.kneighbors(X_scaled)
        self._mean_train_distance = np.mean(distances)
        
        self._is_fitted = True
        return self
    
    def _transform(self, X: np.ndarray) -> np.ndarray:
        """Apply scaling and PCA transformation."""
        X_scaled = self.scaler.transform(X)
        if self.use_pca and self.pca is not None:
            X_scaled = self.pca.transform(X_scaled)
        return X_scaled
    
    def predict(self, X: np.ndarray, reject_unknown: bool = True) -> np.ndarray:
        """
        Predict class labels.
        
        Args:
            X: Feature vectors
            reject_unknown: Whether to apply unknown rejection
        
        Returns:
            Predicted labels (6 = unknown if rejected)
        """
        X_scaled = self._transform(X)
        predictions = self.model.predict(X_scaled)
        
        if reject_unknown:
            distances, _ = self.model.kneighbors(X_scaled)
            avg_distances = np.mean(distances, axis=1)
            
            # Mark high-distance predictions as unknown (class 6)
            threshold = self._mean_train_distance * self.distance_threshold
            predictions = predictions.astype(int)
            predictions[avg_distances > threshold] = 6
        
        return predictions
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Get prediction probabilities."""
        X_scaled = self._transform(X)
        return self.model.predict_proba(X_scaled)
    
    def get_confidence(self, X: np.ndarray) -> np.ndarray:
        """Get confidence scores based on neighbor distances."""
        X_scaled = self._transform(X)
        distances, _ = self.model.kneighbors(X_scaled)
        avg_distances = np.mean(distances, axis=1)
        
        # Convert distance to confidence (inverse relationship)
        max_dist = self._mean_train_distance * self.distance_threshold
        confidence = 1 - np.clip(avg_distances / max_dist, 0, 1)
        return confidence
    
    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        """Calculate accuracy score."""
        X_scaled = self._transform(X)
        return self.model.score(X_scaled, y)
    
    def save(self, path: str) -> None:
        """Save model and scaler to disk."""
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else '.', exist_ok=True)
        joblib.dump({
            'model': self.model,
            'scaler': self.scaler,
            'pca': self.pca,
            'use_pca': self.use_pca,
            'distance_threshold': self.distance_threshold,
            'mean_train_distance': self._mean_train_distance,
            'config': {
                'n_neighbors': self.n_neighbors,
                'weights': self.weights,
                'metric': self.metric
            }
        }, path)
        print(f"k-NN model saved to {path}")
    
    @classmethod
    def load(cls, path: str) -> 'KNNClassifier':
        """Load model from disk."""
        data = joblib.load(path)
        instance = cls(
            n_neighbors=data['config']['n_neighbors'],
            weights=data['config']['weights'],
            metric=data['config']['metric'],
            distance_threshold=data['distance_threshold'],
            use_pca=data.get('use_pca', False)
        )
        instance.model = data['model']
        instance.scaler = data['scaler']
        instance.pca = data.get('pca', None)
        instance._mean_train_distance = data['mean_train_distance']
        instance._is_fitted = True
        return instance
