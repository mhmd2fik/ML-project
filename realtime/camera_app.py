"""
Real-time camera application for material classification.
Uses trained models to classify waste materials from live camera feed.
"""

import cv2
import numpy as np
import sys
import os
import time
import joblib

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.preprocessing import check_image_quality, IMG_SIZE, LABEL_NAMES
from features.hog import HOGExtractor
from features.color_texture import ColorTextureExtractor
from models.train_svm import SVMClassifier
from models.train_knn import KNNClassifier


class MaterialClassifierApp:
    """
    Real-time material classification application.
    """
    
    def __init__(
        self,
        model_path: str,
        extractor_config_path: str,
        model_type: str = 'svm',
        feature_type: str = 'hog',
        blur_threshold: float = 100.0
    ):
        """
        Initialize the camera application.
        
        Args:
            model_path: Path to saved model
            extractor_config_path: Path to feature extractor config
            model_type: 'svm' or 'knn'
            feature_type: 'hog' or 'color_texture'
            blur_threshold: Threshold for blur detection
        """
        self.blur_threshold = blur_threshold
        self.model_type = model_type
        self.feature_type = feature_type
        
        # Load model
        print(f"Loading {model_type.upper()} model...")
        if model_type == 'svm':
            self.model = SVMClassifier.load(model_path)
        else:
            self.model = KNNClassifier.load(model_path)
        
        # Load feature extractor config and create extractor
        print(f"Loading {feature_type} feature extractor...")
        config = joblib.load(extractor_config_path)
        
        if feature_type == 'hog':
            self.extractor = HOGExtractor(
                orientations=config.get('orientations', 9),
                pixels_per_cell=config.get('pixels_per_cell', (8, 8)),
                cells_per_block=config.get('cells_per_block', (2, 2)),
                img_size=config.get('img_size', IMG_SIZE)
            )
        else:
            self.extractor = ColorTextureExtractor(
                color_bins=config.get('color_bins', (8, 8, 8)),
                lbp_radius=config.get('lbp_radius', 1),
                lbp_n_points=config.get('lbp_n_points', 8),
                img_size=config.get('img_size', IMG_SIZE)
            )
        
        # FPS tracking
        self.fps_history = []
        self.max_fps_history = 30
    
    def process_frame(self, frame: np.ndarray) -> tuple:
        """
        Process a single frame and return prediction.
        
        Args:
            frame: BGR image from camera
        
        Returns:
            (predicted_class, confidence, is_quality_ok)
        """
        # Resize for processing
        img = cv2.resize(frame, IMG_SIZE)
        
        # Check image quality
        is_quality_ok = check_image_quality(img, self.blur_threshold)
        
        if not is_quality_ok:
            return 6, 0.0, False  # Unknown due to poor quality
        
        # Extract features
        features = self.extractor.extract(img)
        features = features.reshape(1, -1)
        
        # Predict
        prediction = self.model.predict(features, reject_unknown=True)[0]
        confidence = self.model.get_confidence(features)[0]
        
        return prediction, confidence, True
    
    def draw_overlay(
        self,
        frame: np.ndarray,
        prediction: int,
        confidence: float,
        is_quality_ok: bool,
        fps: float
    ) -> np.ndarray:
        """Draw prediction overlay on frame."""
        h, w = frame.shape[:2]
        
        # Get class name
        class_name = LABEL_NAMES.get(prediction, 'unknown').upper()
        
        # Color based on prediction
        if prediction == 6:
            color = (128, 128, 128)  # Gray for unknown
        elif confidence > 0.7:
            color = (0, 255, 0)  # Green for high confidence
        elif confidence > 0.5:
            color = (0, 255, 255)  # Yellow for medium confidence
        else:
            color = (0, 165, 255)  # Orange for low confidence
        
        # Draw semi-transparent background
        overlay = frame.copy()
        cv2.rectangle(overlay, (10, 10), (350, 130), (0, 0, 0), -1)
        frame = cv2.addWeighted(overlay, 0.6, frame, 0.4, 0)
        
        # Draw text
        cv2.putText(frame, f"Material: {class_name}", (20, 45),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        cv2.putText(frame, f"Confidence: {confidence*100:.1f}%", (20, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(frame, f"FPS: {fps:.1f}", (20, 115),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
        
        # Quality warning
        if not is_quality_ok:
            cv2.putText(frame, "LOW QUALITY - Move closer", (w//2 - 150, h - 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        
        # Draw center guide box
        box_size = 200
        cx, cy = w // 2, h // 2
        cv2.rectangle(frame, (cx - box_size//2, cy - box_size//2),
                      (cx + box_size//2, cy + box_size//2), color, 2)
        
        return frame
    
    def run(self, camera_id: int = 0) -> None:
        """
        Run the real-time camera application.
        
        Args:
            camera_id: Camera device ID (default 0)
        """
        print(f"\nStarting camera (ID: {camera_id})...")
        cap = cv2.VideoCapture(camera_id)
        
        if not cap.isOpened():
            print("Error: Could not open camera")
            return
        
        # Set camera properties
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        
        print("\n" + "="*50)
        print("  Material Stream Identification System")
        print("="*50)
        print("  Press 'q' to quit")
        print("  Press 's' to save current frame")
        print("  Press 'm' to toggle model (SVM/k-NN)")
        print("="*50 + "\n")
        
        frame_count = 0
        start_time = time.time()
        
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Error: Could not read frame")
                break
            
            # Process frame
            frame_start = time.time()
            prediction, confidence, is_quality_ok = self.process_frame(frame)
            process_time = time.time() - frame_start
            
            # Calculate FPS
            frame_count += 1
            elapsed = time.time() - start_time
            fps = frame_count / elapsed if elapsed > 0 else 0
            
            # Draw overlay
            display_frame = self.draw_overlay(
                frame, prediction, confidence, is_quality_ok, fps
            )
            
            # Show frame
            cv2.imshow('Material Classifier', display_frame)
            
            # Handle key presses
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                filename = f"capture_{int(time.time())}.jpg"
                cv2.imwrite(filename, frame)
                print(f"Saved: {filename}")
        
        cap.release()
        cv2.destroyAllWindows()
        print("\nCamera closed.")


def main():
    """Main entry point for camera application."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Material Classification Camera App')
    parser.add_argument('--model', type=str, default='saved_models/svm_hog.joblib',
                        help='Path to trained model')
    parser.add_argument('--extractor', type=str, default='saved_models/hog_config.joblib',
                        help='Path to feature extractor config')
    parser.add_argument('--model-type', type=str, default='svm', choices=['svm', 'knn'],
                        help='Model type')
    parser.add_argument('--feature-type', type=str, default='hog',
                        choices=['hog', 'color_texture'], help='Feature type')
    parser.add_argument('--camera', type=int, default=0, help='Camera ID')
    parser.add_argument('--blur-threshold', type=float, default=100.0,
                        help='Blur detection threshold')
    
    args = parser.parse_args()
    
    app = MaterialClassifierApp(
        model_path=args.model,
        extractor_config_path=args.extractor,
        model_type=args.model_type,
        feature_type=args.feature_type,
        blur_threshold=args.blur_threshold
    )
    
    app.run(camera_id=args.camera)


if __name__ == '__main__':
    main()
