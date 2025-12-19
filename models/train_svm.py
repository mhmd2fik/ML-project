"""
SVM (Support Vector Machine) training module.
Trains SVM classifier with hyperparameter tuning.
"""

import numpy as np
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV
from sklearn.preprocessing import StandardScaler
from typing import Tuple, Dict, Any, Optional
import joblib
import os


class SVMClassifier:
    """
    SVM classifier wrapper with training, prediction, and unknown rejection.
    """
    
    def __init__(
        self,
        kernel: str = 'rbf',
        C: float = 1.0,
        gamma: str = 'scale',
        probability: bool = True,
        confidence_threshold: float = 0.5
    ):
        """
        Initialize SVM classifier.
        
        Args:
            kernel: Kernel type ('linear', 'rbf', 'poly')
            C: Regularization parameter
            gamma: Kernel coefficient
            probability: Enable probability estimates
            confidence_threshold: Threshold for unknown class rejection
        """
        self.kernel = kernel
        self.C = C
        self.gamma = gamma
        self.probability = probability
        self.confidence_threshold = confidence_threshold
        
        self.model = SVC(
            kernel=kernel,
            C=C,
            gamma=gamma,
            probability=probability,
            random_state=42,
            class_weight='balanced'  # Handle class imbalance
        )
        self.scaler = StandardScaler()
        self._is_fitted = False
    
    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        tune_hyperparams: bool = True
    ) -> 'SVMClassifier':
        """
        Train the SVM classifier.
        
        Args:
            X_train: Training features
            y_train: Training labels
            tune_hyperparams: Whether to perform grid search
        
        Returns:
            self
        """
        # Scale features
        X_scaled = self.scaler.fit_transform(X_train)
        
        if tune_hyperparams:
            print("    Performing SVM hyperparameter tuning...")
            # Smaller grid for faster tuning
            param_grid = {
                'C': [1, 10, 100],
                'gamma': ['scale', 0.01],
                'kernel': ['rbf']
            }
            
            grid_search = GridSearchCV(
                SVC(probability=True, random_state=42, class_weight='balanced'),
                param_grid,
                cv=3,  # 3-fold CV for speed
                scoring='accuracy',
                n_jobs=1,
                verbose=0
            )
            grid_search.fit(X_scaled, y_train)
            
            print(f"    Best parameters: {grid_search.best_params_}")
            print(f"    Best CV score: {grid_search.best_score_:.4f}")
            
            self.model = grid_search.best_estimator_
            self.kernel = grid_search.best_params_['kernel']
            self.C = grid_search.best_params_['C']
            self.gamma = grid_search.best_params_['gamma']
        else:
            self.model.fit(X_scaled, y_train)
        
        self._is_fitted = True
        return self
    
    def predict(self, X: np.ndarray, reject_unknown: bool = True) -> np.ndarray:
        """
        Predict class labels.
        
        Args:
            X: Feature vectors
            reject_unknown: Whether to apply unknown rejection
        
        Returns:
            Predicted labels (6 = unknown if rejected)
        """
        X_scaled = self.scaler.transform(X)
        
        if reject_unknown and self.probability:
            proba = self.model.predict_proba(X_scaled)
            max_proba = np.max(proba, axis=1)
            predictions = self.model.predict(X_scaled)
            
            # Mark low-confidence predictions as unknown (class 6)
            predictions = predictions.astype(int)
            predictions[max_proba < self.confidence_threshold] = 6
            return predictions
        else:
            return self.model.predict(X_scaled)
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Get prediction probabilities."""
        X_scaled = self.scaler.transform(X)
        return self.model.predict_proba(X_scaled)
    
    def get_confidence(self, X: np.ndarray) -> np.ndarray:
        """Get confidence scores (max probability)."""
        proba = self.predict_proba(X)
        return np.max(proba, axis=1)
    
    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        """Calculate accuracy score."""
        X_scaled = self.scaler.transform(X)
        return self.model.score(X_scaled, y)
    
    def save(self, path: str) -> None:
        """Save model and scaler to disk."""
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else '.', exist_ok=True)
        joblib.dump({
            'model': self.model,
            'scaler': self.scaler,
            'confidence_threshold': self.confidence_threshold,
            'config': {
                'kernel': self.kernel,
                'C': self.C,
                'gamma': self.gamma
            }
        }, path)
        print(f"SVM model saved to {path}")
    
    @classmethod
    def load(cls, path: str) -> 'SVMClassifier':
        """Load model from disk."""
        data = joblib.load(path)
        instance = cls(
            kernel=data['config']['kernel'],
            C=data['config']['C'],
            gamma=data['config']['gamma'],
            confidence_threshold=data['confidence_threshold']
        )
        instance.model = data['model']
        instance.scaler = data['scaler']
        instance._is_fitted = True
        return instance
