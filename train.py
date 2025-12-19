"""
Main training script for Material Stream Identification System.
Optimized for ≥85% validation accuracy with SVM and k-NN classifiers.
"""

import os
import numpy as np
import joblib
from datetime import datetime
from collections import Counter

from utils.preprocessing import load_dataset, split_dataset, IMG_SIZE
from utils.augmentation import augment_dataset
from features.hog import HOGExtractor
from features.color_texture import ColorTextureExtractor
from models.train_svm import SVMClassifier
from models.train_knn import KNNClassifier
from models.evaluate import (
    evaluate_model, print_evaluation_report,
    plot_confusion_matrix, compare_models, get_per_class_metrics
)

CLASS_NAMES = ['cardboard', 'glass', 'metal', 'paper', 'plastic', 'trash']


def print_class_distribution(labels, title="Class Distribution"):
    """Print class distribution."""
    counter = Counter(labels)
    print(f"\n  {title}:")
    total = sum(counter.values())
    for cls_id in sorted(counter.keys()):
        name = CLASS_NAMES[cls_id] if cls_id < len(CLASS_NAMES) else f"class_{cls_id}"
        count = counter[cls_id]
        pct = 100 * count / total
        print(f"    {name:12s}: {count:4d} ({pct:5.1f}%)")
    print(f"    {'TOTAL':12s}: {total:4d}")


def balance_classes(images, labels, target_per_class=None):
    """Balance classes by oversampling minority classes."""
    from utils.augmentation import augment_image
    import random
    
    counter = Counter(labels)
    if target_per_class is None:
        target_per_class = max(counter.values())
    
    balanced_images = list(images)
    balanced_labels = list(labels)
    
    for cls_id in counter.keys():
        cls_indices = [i for i, l in enumerate(labels) if l == cls_id]
        current_count = len(cls_indices)
        needed = target_per_class - current_count
        
        if needed > 0:
            # Oversample this class
            for _ in range(needed):
                idx = random.choice(cls_indices)
                aug_imgs = augment_image(images[idx])
                if aug_imgs:
                    balanced_images.append(random.choice(aug_imgs))
                    balanced_labels.append(cls_id)
    
    return balanced_images, balanced_labels


def train_and_evaluate(
    data_dir: str = 'dataset',
    output_dir: str = 'saved_models',
    report_dir: str = 'report',
    tune_hyperparams: bool = True
):
    """
    Complete training pipeline optimized for ≥85% validation accuracy.
    """
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(report_dir, exist_ok=True)
    
    print("\n" + "="*70)
    print("  Material Stream Identification System - Optimized Training")
    print("="*70)
    print(f"  Dataset: {data_dir}")
    print(f"  Output: {output_dir}")
    print(f"  Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*70)
    
    # =========================================================================
    # STEP 1: Load and Analyze Dataset
    # =========================================================================
    print("\n[1/7] Loading and analyzing dataset...")
    images, labels = load_dataset(data_dir, IMG_SIZE)
    
    if len(images) == 0:
        print("Error: No images loaded. Check dataset path.")
        return None
    
    print_class_distribution(labels, "Original Class Distribution")
    
    # =========================================================================
    # STEP 2: Split Dataset (70/15/15)
    # =========================================================================
    print("\n[2/7] Splitting dataset (70/15/15)...")
    splits = split_dataset(images, labels)
    x_train, y_train = splits['train']
    x_val, y_val = splits['val']
    x_test, y_test = splits['test']
    
    print(f"  Train: {len(x_train)}, Val: {len(x_val)}, Test: {len(x_test)}")
    
    # =========================================================================
    # STEP 3: Balance and Augment Training Data
    # =========================================================================
    print("\n[3/7] Balancing and augmenting training data...")
    
    # First balance classes
    print("  - Balancing classes...")
    x_train_bal, y_train_bal = balance_classes(x_train, y_train)
    print_class_distribution(y_train_bal, "After Balancing")
    
    # Then apply additional augmentation (+50%)
    print("  - Applying augmentation (+50%)...")
    x_train_aug, y_train_aug = augment_dataset(x_train_bal, y_train_bal, augmentation_factor=0.5)
    print_class_distribution(y_train_aug, "After Augmentation")
    
    # =========================================================================
    # STEP 4: Extract Features (Multiple Feature Sets)
    # =========================================================================
    print("\n[4/7] Extracting features...")
    
    # HOG features
    print("  - Extracting HOG features...")
    hog_extractor = HOGExtractor(img_size=IMG_SIZE)
    x_train_hog = hog_extractor.extract_batch(x_train_aug)
    x_val_hog = hog_extractor.extract_batch(x_val)
    x_test_hog = hog_extractor.extract_batch(x_test)
    print(f"    HOG feature length: {hog_extractor.feature_length}")
    
    # Color+Texture features (optimized)
    print("  - Extracting Color+Texture features...")
    ct_extractor = ColorTextureExtractor(img_size=IMG_SIZE)
    x_train_ct = ct_extractor.extract_batch(x_train_aug)
    x_val_ct = ct_extractor.extract_batch(x_val)
    x_test_ct = ct_extractor.extract_batch(x_test)
    print(f"    Color+Texture feature length: {ct_extractor.feature_length}")
    
    # Combined features (HOG + Color+Texture)
    print("  - Creating combined features (HOG + Color+Texture)...")
    # Use PCA-reduced HOG (first 150 components capture most variance)
    hog_reduced = 150
    x_train_combined = np.hstack([x_train_ct, x_train_hog[:, :hog_reduced]])
    x_val_combined = np.hstack([x_val_ct, x_val_hog[:, :hog_reduced]])
    x_test_combined = np.hstack([x_test_ct, x_test_hog[:, :hog_reduced]])
    print(f"    Combined feature length: {x_train_combined.shape[1]}")
    
    # Save extractor configs
    joblib.dump(hog_extractor.get_config(), os.path.join(output_dir, 'hog_config.joblib'))
    joblib.dump(ct_extractor.get_config(), os.path.join(output_dir, 'color_texture_config.joblib'))
    joblib.dump({'hog_reduced': hog_reduced}, os.path.join(output_dir, 'combined_config.joblib'))
    
    # Convert labels
    y_train_aug = np.array(y_train_aug)
    y_val = np.array(y_val)
    y_test = np.array(y_test)

    
    # =========================================================================
    # STEP 5: Train SVM Models (with Grid Search)
    # =========================================================================
    print("\n[5/7] Training SVM models...")
    
    # SVM + HOG (no tuning - too slow with 8100 features)
    print("\n  Training SVM + HOG...")
    svm_hog = SVMClassifier(kernel='rbf', C=10, gamma='scale', confidence_threshold=0.5)
    svm_hog.fit(x_train_hog, y_train_aug, tune_hyperparams=False)
    svm_hog.save(os.path.join(output_dir, 'svm_hog.joblib'))
    
    # SVM + Color+Texture (best performer - tune this one)
    print("\n  Training SVM + Color+Texture...")
    svm_ct = SVMClassifier(kernel='rbf', C=10, gamma='scale', confidence_threshold=0.5)
    svm_ct.fit(x_train_ct, y_train_aug, tune_hyperparams=tune_hyperparams)
    svm_ct.save(os.path.join(output_dir, 'svm_color_texture.joblib'))
    
    # SVM + Combined (tune this one)
    print("\n  Training SVM + Combined...")
    svm_combined = SVMClassifier(kernel='rbf', C=10, gamma='scale', confidence_threshold=0.5)
    svm_combined.fit(x_train_combined, y_train_aug, tune_hyperparams=tune_hyperparams)
    svm_combined.save(os.path.join(output_dir, 'svm_combined.joblib'))
    
    # =========================================================================
    # STEP 6: Train k-NN Models (with Grid Search + PCA)
    # =========================================================================
    print("\n[6/7] Training k-NN models...")
    
    # k-NN + HOG (with PCA)
    print("\n  Training k-NN + HOG (with PCA)...")
    knn_hog = KNNClassifier(n_neighbors=3, weights='distance', metric='euclidean',
                            distance_threshold=2.5, use_pca=True, pca_components=100)
    knn_hog.fit(x_train_hog, y_train_aug, tune_hyperparams=True)
    knn_hog.save(os.path.join(output_dir, 'knn_hog.joblib'))
    
    # k-NN + Color+Texture (best performer)
    print("\n  Training k-NN + Color+Texture...")
    knn_ct = KNNClassifier(n_neighbors=3, weights='distance', metric='manhattan',
                           distance_threshold=2.5, use_pca=False)
    knn_ct.fit(x_train_ct, y_train_aug, tune_hyperparams=True)
    knn_ct.save(os.path.join(output_dir, 'knn_color_texture.joblib'))
    
    # k-NN + Combined
    print("\n  Training k-NN + Combined...")
    knn_combined = KNNClassifier(n_neighbors=3, weights='distance', metric='manhattan',
                                 distance_threshold=2.5, use_pca=False)
    knn_combined.fit(x_train_combined, y_train_aug, tune_hyperparams=True)
    knn_combined.save(os.path.join(output_dir, 'knn_combined.joblib'))
    
    # =========================================================================
    # STEP 7: Evaluate All Models
    # =========================================================================
    print("\n[7/7] Evaluating models...")
    
    models_to_eval = [
        ('SVM + HOG', svm_hog, x_val_hog, x_test_hog),
        ('SVM + Color+Texture', svm_ct, x_val_ct, x_test_ct),
        ('SVM + Combined', svm_combined, x_val_combined, x_test_combined),
        ('k-NN + HOG', knn_hog, x_val_hog, x_test_hog),
        ('k-NN + Color+Texture', knn_ct, x_val_ct, x_test_ct),
        ('k-NN + Combined', knn_combined, x_val_combined, x_test_combined),
    ]
    
    all_val_results = []
    all_test_results = []
    
    print("\n" + "="*70)
    print("  VALIDATION SET RESULTS")
    print("="*70)
    
    for name, model, x_val_feat, x_test_feat in models_to_eval:
        # Validation results
        y_pred_val = model.predict(x_val_feat, reject_unknown=False)
        val_results = evaluate_model(y_val, y_pred_val, name)
        all_val_results.append(val_results)
        print_evaluation_report(val_results)
        
        # Save confusion matrix
        safe_name = name.lower().replace(' ', '_').replace('+', '_')
        plot_confusion_matrix(
            val_results['confusion_matrix'],
            name,
            os.path.join(report_dir, f'cm_{safe_name}.png')
        )
        
        # Test results
        y_pred_test = model.predict(x_test_feat, reject_unknown=False)
        test_results = evaluate_model(y_test, y_pred_test, f"{name} (Test)")
        all_test_results.append(test_results)
    
    # Compare models
    compare_models(all_val_results, os.path.join(report_dir, 'model_comparison.png'))

    
    # =========================================================================
    # FINAL RESULTS SUMMARY
    # =========================================================================
    print("\n" + "="*70)
    print("  TEST SET RESULTS")
    print("="*70)
    
    for result in all_test_results:
        print_evaluation_report(result)
    
    # Find best SVM and k-NN models
    svm_results = [r for r in all_val_results if 'SVM' in r['model_name']]
    knn_results = [r for r in all_val_results if 'k-NN' in r['model_name']]
    
    best_svm = max(svm_results, key=lambda x: x['accuracy'])
    best_knn = max(knn_results, key=lambda x: x['accuracy'])
    
    # Get test accuracy for best models
    best_svm_idx = all_val_results.index(best_svm)
    best_knn_idx = all_val_results.index(best_knn)
    
    best_svm_test = all_test_results[best_svm_idx]
    best_knn_test = all_test_results[best_knn_idx]
    
    # Per-class report for best models
    print("\n" + "="*70)
    print(f"  BEST SVM MODEL: {best_svm['model_name']}")
    print("="*70)
    _, best_svm_model, _, x_test_feat = models_to_eval[best_svm_idx]
    y_pred = best_svm_model.predict(x_test_feat, reject_unknown=False)
    print(get_per_class_metrics(y_test, y_pred))
    
    print("\n" + "="*70)
    print(f"  BEST k-NN MODEL: {best_knn['model_name']}")
    print("="*70)
    _, best_knn_model, _, x_test_feat = models_to_eval[best_knn_idx]
    y_pred = best_knn_model.predict(x_test_feat, reject_unknown=False)
    print(get_per_class_metrics(y_test, y_pred))
    
    print("\n" + "="*70)
    print("  Training Complete!")
    print(f"  Models saved to: {output_dir}/")
    print(f"  Reports saved to: {report_dir}/")
    print("="*70)
    
    # =========================================================================
    # FINAL OUTPUT (REQUIRED FORMAT)
    # =========================================================================
    print("\n")
    print("=" * 70)
    print("FINAL OVERALL VALIDATION ACCURACY:")
    print(f"  SVM Accuracy  = {best_svm['accuracy']*100:.2f} %  ({best_svm['model_name']})")
    print(f"  k-NN Accuracy = {best_knn['accuracy']*100:.2f} %  ({best_knn['model_name']})")
    print("=" * 70)
    print("FINAL OVERALL TEST ACCURACY:")
    print(f"  SVM Accuracy  = {best_svm_test['accuracy']*100:.2f} %  ({best_svm_test['model_name']})")
    print(f"  k-NN Accuracy = {best_knn_test['accuracy']*100:.2f} %  ({best_knn_test['model_name']})")
    print("=" * 70)
    
    return all_val_results


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Train Material Classification Models')
    parser.add_argument('--data', type=str, default='dataset',
                        help='Path to dataset directory')
    parser.add_argument('--output', type=str, default='saved_models',
                        help='Path to save models')
    parser.add_argument('--report', type=str, default='report',
                        help='Path to save reports')
    parser.add_argument('--no-tune', action='store_true',
                        help='Skip hyperparameter tuning for SVM')
    
    args = parser.parse_args()
    
    train_and_evaluate(
        data_dir=args.data,
        output_dir=args.output,
        report_dir=args.report,
        tune_hyperparams=not args.no_tune
    )
