#!/usr/bin/env python3
"""
Main Training Script for Sepsis Early Detection System

This script orchestrates the complete training pipeline:
1. Generate synthetic data
2. Preprocess and engineer features
3. Train all models
4. Evaluate and compare models
5. Save the best model for deployment
"""

import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

import argparse
import numpy as np
import pandas as pd
from datetime import datetime

from src.data.synthetic_generator import SyntheticICUDataGenerator
from src.data.preprocessor import DataPreprocessor
from src.data.feature_engineering import FeatureEngineer
from src.models.baseline import LogisticRegressionModel, RandomForestModel
from src.models.xgboost_model import XGBoostSepsisModel
from src.models.ensemble import EnsembleModel
from src.evaluation.metrics import SepsisMetrics
from src.explainability.shap_explainer import SepsisExplainer


def generate_data(args):
    """Generate synthetic ICU data."""
    print("\n" + "=" * 60)
    print("STEP 1: Generating Synthetic Data")
    print("=" * 60)

    generator = SyntheticICUDataGenerator()
    demographics, vitals, labs = generator.generate_dataset()
    generator.save_dataset(demographics, vitals, labs)

    return demographics, vitals, labs


def preprocess_data(demographics, vitals, labs, args):
    """Preprocess and engineer features."""
    print("\n" + "=" * 60)
    print("STEP 2: Preprocessing Data")
    print("=" * 60)

    preprocessor = DataPreprocessor()

    # Merge datasets
    print("Merging datasets...")
    merged = preprocessor.merge_data(demographics, vitals, labs)

    # Impute missing values
    print("Imputing missing values...")
    merged = preprocessor.impute_missing_values(merged)

    # Encode categorical variables
    print("Encoding categorical variables...")
    merged = preprocessor.encode_categorical(merged)

    # Engineer features
    print("\nEngineering features...")
    engineer = FeatureEngineer()
    engineered, new_features = engineer.engineer_features(merged)

    # Prepare feature columns
    feature_cols = (
        preprocessor.VITAL_COLUMNS +
        preprocessor.LAB_COLUMNS +
        ['age', 'bmi', 'gender_encoded'] +
        [col for col in engineered.columns if col.startswith('comorbidity_')] +
        new_features
    )
    feature_cols = [col for col in feature_cols if col in engineered.columns]

    print(f"Total features: {len(feature_cols)}")

    # Split data
    print("\nSplitting data...")
    train_df, val_df, test_df = preprocessor.temporal_train_test_split(engineered)

    # Normalize
    print("Normalizing features...")
    train_df = preprocessor.normalize_features(train_df, fit=True)
    val_df = preprocessor.normalize_features(val_df, fit=False)
    test_df = preprocessor.normalize_features(test_df, fit=False)

    # Save preprocessor
    preprocessor.save_preprocessor()

    return train_df, val_df, test_df, feature_cols, preprocessor


def train_models(train_df, val_df, test_df, feature_cols, args):
    """Train all models and return the best one."""
    print("\n" + "=" * 60)
    print("STEP 3: Training Models")
    print("=" * 60)

    y_train = train_df['sepsis_label'].values
    y_val = val_df['sepsis_label'].values
    y_test = test_df['sepsis_label'].values

    metrics = SepsisMetrics()
    results = {}

    # 1. Logistic Regression
    if args.train_lr:
        print("\n--- Training Logistic Regression ---")
        lr_model = LogisticRegressionModel()
        lr_model.fit(train_df, y_train, feature_cols)

        y_prob = lr_model.predict_proba(test_df)
        lr_results = metrics.evaluate_model(y_test, y_prob, test_df)
        metrics.print_evaluation_report(lr_results, "Logistic Regression")
        results['logistic_regression'] = {
            'model': lr_model,
            'metrics': lr_results
        }
        lr_model.save("models/logistic_regression.joblib")

    # 2. Random Forest
    if args.train_rf:
        print("\n--- Training Random Forest ---")
        rf_model = RandomForestModel()
        rf_model.fit(train_df, y_train, feature_cols)

        y_prob = rf_model.predict_proba(test_df)
        rf_results = metrics.evaluate_model(y_test, y_prob, test_df)
        metrics.print_evaluation_report(rf_results, "Random Forest")
        results['random_forest'] = {
            'model': rf_model,
            'metrics': rf_results
        }
        rf_model.save("models/random_forest.joblib")

    # 3. XGBoost (primary production model)
    if args.train_xgb:
        print("\n--- Training XGBoost ---")
        xgb_model = XGBoostSepsisModel()
        xgb_model.fit(
            train_df, y_train, feature_cols,
            eval_set=(val_df, y_val),
            early_stopping_rounds=20
        )

        y_prob = xgb_model.predict_proba(test_df)
        xgb_results = metrics.evaluate_model(y_test, y_prob, test_df)
        metrics.print_evaluation_report(xgb_results, "XGBoost")
        results['xgboost'] = {
            'model': xgb_model,
            'metrics': xgb_results
        }
        xgb_model.save("models/xgboost.joblib")

    # 4. Ensemble
    if args.train_ensemble and len(results) >= 2:
        print("\n--- Creating Ensemble ---")
        ensemble = EnsembleModel()

        for name, data in results.items():
            ensemble.add_model(name, data['model'])

        # Optimize weights
        ensemble.optimize_weights(val_df, y_val, feature_cols)

        y_prob = ensemble.predict_proba(test_df)
        ensemble_results = metrics.evaluate_model(y_test, y_prob, test_df)
        metrics.print_evaluation_report(ensemble_results, "Ensemble")
        results['ensemble'] = {
            'model': ensemble,
            'metrics': ensemble_results
        }
        ensemble.save("models/ensemble.joblib")

    return results


def evaluate_and_select_best(results, test_df, feature_cols, args):
    """Compare models and select the best one."""
    print("\n" + "=" * 60)
    print("STEP 4: Model Comparison and Selection")
    print("=" * 60)

    # Compare AUROC across models
    comparison_data = []
    for name, data in results.items():
        comparison_data.append({
            'Model': name,
            'AUROC': data['metrics']['auroc'],
            'AUPRC': data['metrics']['auprc'],
            'Sensitivity': data['metrics']['sensitivity'],
            'Specificity': data['metrics']['specificity'],
            'F1': data['metrics']['f1_score'],
            'False Alarm Rate': data['metrics']['false_alarm_rate']
        })

    comparison_df = pd.DataFrame(comparison_data)
    comparison_df = comparison_df.sort_values('AUROC', ascending=False)

    print("\nModel Comparison:")
    print(comparison_df.to_string(index=False))

    # Select best model based on AUROC
    best_model_name = comparison_df.iloc[0]['Model']
    best_model = results[best_model_name]['model']

    print(f"\nBest Model: {best_model_name} (AUROC: {comparison_df.iloc[0]['AUROC']:.4f})")

    # Save best model as production model
    if hasattr(best_model, 'save'):
        best_model.save("models/best_model.joblib")

    return best_model_name, best_model


def create_explainer(best_model, train_df, feature_cols, args):
    """Create SHAP explainer for the best model."""
    print("\n" + "=" * 60)
    print("STEP 5: Creating Explainability Layer")
    print("=" * 60)

    explainer = SepsisExplainer()

    if hasattr(best_model, 'model'):
        # For wrapper models
        model_obj = best_model.model
    else:
        model_obj = best_model

    try:
        explainer.fit(model_obj, train_df, feature_cols, model_type='tree')
        explainer.save("models/explainer_metadata.joblib")

        # Test explanation
        print("\nTesting explanation generation...")
        global_importance = explainer.get_global_importance(train_df.sample(min(100, len(train_df))))
        print("\nTop 10 Global Feature Importance:")
        print(global_importance.head(10).to_string(index=False))

    except Exception as e:
        print(f"Warning: Could not create explainer: {e}")

    return explainer


def main():
    """Main training pipeline."""
    parser = argparse.ArgumentParser(description='Train Sepsis Early Detection Models')

    parser.add_argument('--generate-data', action='store_true', default=True,
                        help='Generate synthetic data')
    parser.add_argument('--train-lr', action='store_true', default=True,
                        help='Train Logistic Regression')
    parser.add_argument('--train-rf', action='store_true', default=True,
                        help='Train Random Forest')
    parser.add_argument('--train-xgb', action='store_true', default=True,
                        help='Train XGBoost')
    parser.add_argument('--train-ensemble', action='store_true', default=True,
                        help='Train Ensemble')
    parser.add_argument('--skip-explain', action='store_true', default=False,
                        help='Skip explainability setup')

    args = parser.parse_args()

    print("\n" + "=" * 60)
    print("SEPSIS EARLY DETECTION SYSTEM - TRAINING PIPELINE")
    print("=" * 60)
    print(f"Start time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    # Ensure models directory exists
    Path("models").mkdir(exist_ok=True)

    # Step 1: Generate data
    if args.generate_data:
        demographics, vitals, labs = generate_data(args)
    else:
        # Load existing data
        preprocessor = DataPreprocessor()
        demographics, vitals, labs = preprocessor.load_data()

    # Step 2: Preprocess
    train_df, val_df, test_df, feature_cols, preprocessor = preprocess_data(
        demographics, vitals, labs, args
    )

    # Step 3: Train models
    results = train_models(train_df, val_df, test_df, feature_cols, args)

    # Step 4: Evaluate and select best
    if results:
        best_name, best_model = evaluate_and_select_best(
            results, test_df, feature_cols, args
        )

        # Step 5: Create explainer
        if not args.skip_explain:
            create_explainer(best_model, train_df, feature_cols, args)

    print("\n" + "=" * 60)
    print("TRAINING COMPLETE")
    print("=" * 60)
    print(f"End time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("\nTo start the API server: python -m src.api.main")
    print("To start the dashboard: streamlit run dashboard/app.py")


if __name__ == "__main__":
    main()
