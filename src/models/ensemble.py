"""
Ensemble Model for Sepsis Prediction

Combines multiple models for improved robustness:
- Weighted averaging
- Stacking with meta-learner
- Dynamic model selection
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Any
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict
import joblib
from pathlib import Path
import yaml

from .baseline import LogisticRegressionModel, RandomForestModel, BaseModel
from .xgboost_model import XGBoostSepsisModel
from .lstm_model import LSTMSepsisModel


class EnsembleModel:
    """
    Ensemble model combining multiple sepsis prediction models.

    Supports:
    - Weighted averaging of predictions
    - Stacking with meta-learner
    - Automatic weight optimization
    """

    def __init__(self, config_path: str = "config/config.yaml"):
        """Initialize ensemble model."""
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)

        self.models: Dict[str, Any] = {}
        self.weights: Dict[str, float] = {}
        self.meta_learner = None
        self.ensemble_method = 'weighted_average'
        self.is_fitted = False

    def add_model(
        self,
        name: str,
        model: Any,
        weight: float = 1.0
    ) -> 'EnsembleModel':
        """
        Add a model to the ensemble.

        Args:
            name: Model identifier
            model: Fitted model object
            weight: Initial weight for weighted averaging

        Returns:
            Self for method chaining
        """
        self.models[name] = model
        self.weights[name] = weight

        print(f"Added model '{name}' with weight {weight}")
        return self

    def set_weights(self, weights: Dict[str, float]) -> 'EnsembleModel':
        """
        Set model weights for weighted averaging.

        Args:
            weights: Dictionary mapping model names to weights
        """
        for name, weight in weights.items():
            if name in self.models:
                self.weights[name] = weight
            else:
                print(f"Warning: Model '{name}' not found in ensemble")

        # Normalize weights
        total = sum(self.weights.values())
        self.weights = {k: v/total for k, v in self.weights.items()}

        return self

    def optimize_weights(
        self,
        X: pd.DataFrame,
        y: np.ndarray,
        feature_columns: List[str],
        metric: str = 'auroc'
    ) -> Dict[str, float]:
        """
        Optimize ensemble weights based on validation performance.

        Uses grid search over weight combinations.

        Args:
            X: Validation features
            y: Validation labels
            feature_columns: Feature column names
            metric: Metric to optimize ('auroc', 'auprc', 'f1')

        Returns:
            Optimized weights dictionary
        """
        from sklearn.metrics import roc_auc_score, average_precision_score, f1_score
        from itertools import product

        # Get predictions from all models
        predictions = {}
        for name, model in self.models.items():
            try:
                if isinstance(model, LSTMSepsisModel):
                    predictions[name] = model.predict_proba(X)
                else:
                    predictions[name] = model.predict_proba(X)
            except Exception as e:
                print(f"Warning: Could not get predictions from {name}: {e}")

        if len(predictions) < 2:
            print("Need at least 2 models for weight optimization")
            return self.weights

        # Grid search over weights
        model_names = list(predictions.keys())
        weight_options = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]

        best_score = -float('inf')
        best_weights = None

        for weight_combo in product(weight_options, repeat=len(model_names)):
            if sum(weight_combo) == 0:
                continue

            # Normalize weights
            total = sum(weight_combo)
            weights = {name: w/total for name, w in zip(model_names, weight_combo)}

            # Compute weighted average prediction
            ensemble_pred = np.zeros(len(y))
            for name, weight in weights.items():
                ensemble_pred += weight * predictions[name]

            # Calculate metric
            if metric == 'auroc':
                score = roc_auc_score(y, ensemble_pred)
            elif metric == 'auprc':
                score = average_precision_score(y, ensemble_pred)
            elif metric == 'f1':
                score = f1_score(y, (ensemble_pred >= 0.5).astype(int))
            else:
                score = roc_auc_score(y, ensemble_pred)

            if score > best_score:
                best_score = score
                best_weights = weights

        print(f"Optimized weights (optimizing {metric}):")
        for name, weight in best_weights.items():
            print(f"  {name}: {weight:.2f}")
        print(f"Best {metric}: {best_score:.4f}")

        self.weights = best_weights
        return best_weights

    def fit_stacking(
        self,
        train_df: pd.DataFrame,
        y_train: np.ndarray,
        feature_columns: List[str],
        cv: int = 5
    ) -> 'EnsembleModel':
        """
        Fit stacking ensemble with meta-learner.

        Uses cross-validated predictions from base models as features
        for a meta-learner (Logistic Regression).

        Args:
            train_df: Training dataframe
            y_train: Training labels
            feature_columns: Feature column names
            cv: Number of cross-validation folds
        """
        self.ensemble_method = 'stacking'

        # Get out-of-fold predictions from each model
        meta_features = []
        model_names = []

        for name, model in self.models.items():
            print(f"Getting OOF predictions for {name}...")

            try:
                if isinstance(model, LSTMSepsisModel):
                    # For LSTM, use simple prediction (cross-val is complex)
                    preds = model.predict_proba(train_df)
                else:
                    # Use cross-validated predictions for sklearn-compatible models
                    X_train = train_df[feature_columns].values
                    preds = cross_val_predict(
                        model.model, X_train, y_train,
                        cv=cv, method='predict_proba'
                    )[:, 1]

                meta_features.append(preds)
                model_names.append(name)

            except Exception as e:
                print(f"Warning: Could not get OOF predictions from {name}: {e}")

        if len(meta_features) < 2:
            print("Need at least 2 models for stacking")
            return self

        # Create meta-feature matrix
        meta_X = np.column_stack(meta_features)

        # Train meta-learner
        print("\nTraining meta-learner...")
        self.meta_learner = LogisticRegression(
            C=1.0,
            max_iter=1000,
            random_state=self.config['training']['random_state']
        )
        self.meta_learner.fit(meta_X, y_train)

        # Print meta-learner coefficients
        print("\nMeta-learner coefficients:")
        for name, coef in zip(model_names, self.meta_learner.coef_[0]):
            print(f"  {name}: {coef:.4f}")

        self.is_fitted = True
        return self

    def predict_proba(
        self,
        X: pd.DataFrame,
        feature_columns: Optional[List[str]] = None
    ) -> np.ndarray:
        """
        Predict probabilities using ensemble.

        Args:
            X: Input dataframe
            feature_columns: Feature columns (required for some models)

        Returns:
            Array of predicted probabilities
        """
        # Get predictions from all models
        predictions = {}

        for name, model in self.models.items():
            try:
                if isinstance(model, LSTMSepsisModel):
                    predictions[name] = model.predict_proba(X)
                else:
                    predictions[name] = model.predict_proba(X)
            except Exception as e:
                print(f"Warning: Could not get predictions from {name}: {e}")

        if len(predictions) == 0:
            raise ValueError("No valid predictions from any model")

        if self.ensemble_method == 'stacking' and self.meta_learner is not None:
            # Stacking: use meta-learner
            meta_X = np.column_stack([predictions[name] for name in predictions])
            return self.meta_learner.predict_proba(meta_X)[:, 1]

        else:
            # Weighted average
            ensemble_pred = np.zeros(len(X))

            for name, preds in predictions.items():
                weight = self.weights.get(name, 1.0 / len(predictions))
                # Handle potential length mismatch
                if len(preds) == len(ensemble_pred):
                    ensemble_pred += weight * preds

            # Normalize if weights don't sum to 1
            total_weight = sum(
                self.weights.get(name, 1.0/len(predictions))
                for name in predictions
            )
            ensemble_pred /= total_weight

            return ensemble_pred

    def predict(
        self,
        X: pd.DataFrame,
        threshold: float = 0.5,
        feature_columns: Optional[List[str]] = None
    ) -> np.ndarray:
        """Predict binary labels."""
        probas = self.predict_proba(X, feature_columns)
        return (probas >= threshold).astype(int)

    def get_model_contributions(
        self,
        X: pd.DataFrame
    ) -> pd.DataFrame:
        """
        Get individual model contributions for each prediction.

        Useful for understanding which models are most influential.
        """
        contributions = {'index': range(len(X))}

        for name, model in self.models.items():
            try:
                if isinstance(model, LSTMSepsisModel):
                    preds = model.predict_proba(X)
                else:
                    preds = model.predict_proba(X)
                contributions[name] = preds
            except Exception as e:
                print(f"Warning: Could not get predictions from {name}: {e}")

        return pd.DataFrame(contributions)

    def save(self, path: str) -> None:
        """Save ensemble to disk."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)

        save_dict = {
            'weights': self.weights,
            'ensemble_method': self.ensemble_method,
            'meta_learner': self.meta_learner,
            'is_fitted': self.is_fitted,
            'model_names': list(self.models.keys())
        }

        joblib.dump(save_dict, path)
        print(f"Ensemble saved to {path}")
        print("Note: Individual models must be saved separately")

    def load(
        self,
        path: str,
        models: Dict[str, Any]
    ) -> 'EnsembleModel':
        """
        Load ensemble from disk.

        Args:
            path: Path to saved ensemble
            models: Dictionary of loaded model objects
        """
        save_dict = joblib.load(path)

        self.weights = save_dict['weights']
        self.ensemble_method = save_dict['ensemble_method']
        self.meta_learner = save_dict['meta_learner']
        self.is_fitted = save_dict['is_fitted']
        self.models = models

        print(f"Ensemble loaded from {path}")
        return self


def create_ensemble(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_columns: List[str],
    target_column: str = 'sepsis_label'
) -> Tuple[EnsembleModel, Dict]:
    """
    Create and evaluate ensemble model.

    Args:
        train_df: Training dataframe
        val_df: Validation dataframe
        test_df: Test dataframe
        feature_columns: Feature column names
        target_column: Target column name

    Returns:
        Tuple of (ensemble_model, metrics_dict)
    """
    from src.evaluation.metrics import SepsisMetrics

    y_train = train_df[target_column].values
    y_val = val_df[target_column].values
    y_test = test_df[target_column].values

    metrics_calculator = SepsisMetrics()

    print("\n" + "=" * 50)
    print("Creating Ensemble Model")
    print("=" * 50)

    # Train individual models
    print("\n--- Training Logistic Regression ---")
    lr_model = LogisticRegressionModel()
    lr_model.fit(train_df, y_train, feature_columns)

    print("\n--- Training Random Forest ---")
    rf_model = RandomForestModel()
    rf_model.fit(train_df, y_train, feature_columns)

    print("\n--- Training XGBoost ---")
    xgb_model = XGBoostSepsisModel()
    xgb_model.fit(
        train_df, y_train, feature_columns,
        eval_set=(val_df, y_val)
    )

    # Create ensemble
    ensemble = EnsembleModel()
    ensemble.add_model('logistic_regression', lr_model, weight=0.15)
    ensemble.add_model('random_forest', rf_model, weight=0.25)
    ensemble.add_model('xgboost', xgb_model, weight=0.60)

    # Optimize weights
    print("\n--- Optimizing Ensemble Weights ---")
    ensemble.optimize_weights(val_df, y_val, feature_columns)

    # Evaluate ensemble
    print("\n--- Ensemble Validation Results ---")
    y_prob_val = ensemble.predict_proba(val_df)
    val_metrics = metrics_calculator.evaluate_model(y_val, y_prob_val, val_df)
    metrics_calculator.print_evaluation_report(val_metrics, "Ensemble (Validation)")

    print("\n--- Ensemble Test Results ---")
    y_prob_test = ensemble.predict_proba(test_df)
    test_metrics = metrics_calculator.evaluate_model(y_test, y_prob_test, test_df)
    metrics_calculator.print_evaluation_report(test_metrics, "Ensemble (Test)")

    # Compare with individual models
    print("\n--- Model Comparison ---")
    model_results = {
        'Ensemble': test_metrics,
        'Logistic Regression': metrics_calculator.evaluate_model(
            y_test, lr_model.predict_proba(test_df), test_df
        ),
        'Random Forest': metrics_calculator.evaluate_model(
            y_test, rf_model.predict_proba(test_df), test_df
        ),
        'XGBoost': metrics_calculator.evaluate_model(
            y_test, xgb_model.predict_proba(test_df), test_df
        )
    }

    comparison = metrics_calculator.compare_models(model_results)
    print(comparison.to_string())

    ensemble.is_fitted = True

    return ensemble, {
        'validation': val_metrics,
        'test': test_metrics,
        'comparison': comparison,
        'individual_models': {
            'logistic_regression': lr_model,
            'random_forest': rf_model,
            'xgboost': xgb_model
        }
    }


def main():
    """Create and evaluate ensemble model."""
    import sys
    sys.path.insert(0, str(Path(__file__).parent.parent.parent))

    from src.data.preprocessor import DataPreprocessor
    from src.data.feature_engineering import FeatureEngineer

    # Load and preprocess data
    print("Loading and preprocessing data...")
    preprocessor = DataPreprocessor()
    demographics, vitals, labs = preprocessor.load_data()
    merged = preprocessor.merge_data(demographics, vitals, labs)
    merged = preprocessor.impute_missing_values(merged)
    merged = preprocessor.encode_categorical(merged)

    # Engineer features
    print("Engineering features...")
    engineer = FeatureEngineer()
    engineered, new_features = engineer.engineer_features(merged)

    # Get all feature columns
    feature_cols = (
        preprocessor.VITAL_COLUMNS +
        preprocessor.LAB_COLUMNS +
        ['age', 'bmi', 'gender_encoded'] +
        [col for col in engineered.columns if col.startswith('comorbidity_')] +
        new_features
    )
    feature_cols = [col for col in feature_cols if col in engineered.columns]

    # Split data
    print("Splitting data...")
    train_df, val_df, test_df = preprocessor.temporal_train_test_split(engineered)

    # Normalize
    train_df = preprocessor.normalize_features(train_df, fit=True)
    val_df = preprocessor.normalize_features(val_df, fit=False)
    test_df = preprocessor.normalize_features(test_df, fit=False)

    # Create ensemble
    ensemble, results = create_ensemble(
        train_df, val_df, test_df, feature_cols
    )

    # Save ensemble and individual models
    ensemble.save("models/ensemble.joblib")

    for name, model in results['individual_models'].items():
        model.save(f"models/{name}.joblib")

    preprocessor.save_preprocessor()

    print("\nEnsemble model trained and saved!")


if __name__ == "__main__":
    main()
