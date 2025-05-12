"""
XGBoost Model for Sepsis Prediction

Implements XGBoost with:
- Temporal feature aggregation
- Hyperparameter tuning
- Feature importance analysis
- Early stopping
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Any
import xgboost as xgb
from sklearn.model_selection import cross_val_score, GridSearchCV
import joblib
from pathlib import Path
import yaml

from .baseline import BaseModel


class XGBoostSepsisModel(BaseModel):
    """
    XGBoost model optimized for sepsis prediction.

    Features:
    - Handles class imbalance through scale_pos_weight
    - Early stopping to prevent overfitting
    - Built-in feature importance
    """

    def __init__(self, config_path: str = "config/config.yaml"):
        """Initialize XGBoost model."""
        super().__init__(config_path)

        xgb_config = self.config['training']['xgboost']

        self.params = {
            'n_estimators': xgb_config['n_estimators'],
            'max_depth': xgb_config['max_depth'],
            'learning_rate': xgb_config['learning_rate'],
            'subsample': xgb_config['subsample'],
            'colsample_bytree': xgb_config['colsample_bytree'],
            'scale_pos_weight': xgb_config['scale_pos_weight'],
            'objective': 'binary:logistic',
            'eval_metric': 'auc',
            'use_label_encoder': False,
            'random_state': self.config['training']['random_state'],
            'n_jobs': -1
        }

        self.model = xgb.XGBClassifier(**self.params)
        self.best_iteration = None

    def fit(
        self,
        X: pd.DataFrame,
        y: np.ndarray,
        feature_columns: List[str],
        eval_set: Optional[Tuple[pd.DataFrame, np.ndarray]] = None,
        early_stopping_rounds: int = 20
    ) -> 'XGBoostSepsisModel':
        """
        Fit XGBoost model with optional early stopping.

        Args:
            X: Training feature dataframe
            y: Training labels
            feature_columns: List of feature column names
            eval_set: Optional (X_val, y_val) tuple for early stopping
            early_stopping_rounds: Rounds without improvement before stopping
        """
        self.feature_columns = feature_columns
        X_train = X[feature_columns].values

        print(f"Training XGBoost on {X_train.shape[0]} samples, {X_train.shape[1]} features")

        fit_params = {}

        if eval_set is not None:
            X_val, y_val = eval_set
            X_val_arr = X_val[feature_columns].values
            fit_params['eval_set'] = [(X_val_arr, y_val)]
            fit_params['verbose'] = 50

        self.model.fit(X_train, y, **fit_params)
        self.is_fitted = True

        if hasattr(self.model, 'best_iteration'):
            self.best_iteration = self.model.best_iteration
            print(f"Best iteration: {self.best_iteration}")

        print(f"Training complete.")

        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Predict probability of sepsis."""
        if not self.is_fitted:
            raise ValueError("Model must be fitted before prediction")

        X_pred = X[self.feature_columns].values
        return self.model.predict_proba(X_pred)[:, 1]

    def get_feature_importance(
        self,
        importance_type: str = 'gain'
    ) -> pd.DataFrame:
        """
        Get feature importance.

        Args:
            importance_type: Type of importance ('weight', 'gain', 'cover')
                - weight: Number of times feature is used in trees
                - gain: Average gain when feature is used
                - cover: Average coverage when feature is used
        """
        if not self.is_fitted:
            return None

        importance = self.model.get_booster().get_score(
            importance_type=importance_type
        )

        # Map feature names
        feature_map = {f'f{i}': name for i, name in enumerate(self.feature_columns)}

        importance_df = pd.DataFrame([
            {'feature': feature_map.get(k, k), 'importance': v}
            for k, v in importance.items()
        ])

        if len(importance_df) == 0:
            # Fallback to feature_importances_ attribute
            importance_df = pd.DataFrame({
                'feature': self.feature_columns,
                'importance': self.model.feature_importances_
            })

        return importance_df.sort_values('importance', ascending=False)

    def cross_validate(
        self,
        X: pd.DataFrame,
        y: np.ndarray,
        feature_columns: List[str],
        cv: int = 5
    ) -> Dict[str, float]:
        """Perform cross-validation."""
        X_cv = X[feature_columns].values

        scores = cross_val_score(
            self.model, X_cv, y,
            cv=cv, scoring='roc_auc'
        )

        return {
            'cv_auroc_mean': scores.mean(),
            'cv_auroc_std': scores.std()
        }

    def tune_hyperparameters(
        self,
        X: pd.DataFrame,
        y: np.ndarray,
        feature_columns: List[str],
        param_grid: Optional[Dict] = None,
        cv: int = 3
    ) -> Dict[str, Any]:
        """
        Tune hyperparameters using GridSearchCV.

        Args:
            X: Feature dataframe
            y: Target labels
            feature_columns: Feature column names
            param_grid: Optional custom parameter grid
            cv: Number of cross-validation folds

        Returns:
            Dictionary with best parameters and score
        """
        if param_grid is None:
            param_grid = {
                'max_depth': [4, 6, 8],
                'learning_rate': [0.05, 0.1, 0.2],
                'n_estimators': [100, 200, 300],
                'subsample': [0.7, 0.8, 0.9]
            }

        X_train = X[feature_columns].values

        base_model = xgb.XGBClassifier(
            objective='binary:logistic',
            eval_metric='auc',
            scale_pos_weight=self.params['scale_pos_weight'],
            random_state=self.config['training']['random_state'],
            n_jobs=-1
        )

        grid_search = GridSearchCV(
            base_model,
            param_grid,
            cv=cv,
            scoring='roc_auc',
            verbose=1,
            n_jobs=-1
        )

        print("Starting hyperparameter search...")
        grid_search.fit(X_train, y)

        print(f"\nBest parameters: {grid_search.best_params_}")
        print(f"Best AUROC: {grid_search.best_score_:.4f}")

        # Update model with best parameters
        self.model = grid_search.best_estimator_
        self.params.update(grid_search.best_params_)

        return {
            'best_params': grid_search.best_params_,
            'best_score': grid_search.best_score_,
            'cv_results': grid_search.cv_results_
        }

    def plot_feature_importance(
        self,
        top_n: int = 20,
        importance_type: str = 'gain'
    ) -> None:
        """
        Plot feature importance.

        Requires matplotlib.
        """
        import matplotlib.pyplot as plt

        importance_df = self.get_feature_importance(importance_type)

        if importance_df is None or len(importance_df) == 0:
            print("No feature importance available")
            return

        top_features = importance_df.head(top_n)

        plt.figure(figsize=(10, 8))
        plt.barh(
            range(len(top_features)),
            top_features['importance'].values,
            align='center'
        )
        plt.yticks(range(len(top_features)), top_features['feature'].values)
        plt.xlabel(f'Importance ({importance_type})')
        plt.title(f'Top {top_n} Feature Importance')
        plt.tight_layout()
        plt.gca().invert_yaxis()

        return plt.gcf()

    def save(self, path: str) -> None:
        """Save model to disk."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)

        # Save XGBoost model in native format for better compatibility
        model_data = {
            'params': self.params,
            'feature_columns': self.feature_columns,
            'is_fitted': self.is_fitted,
            'best_iteration': self.best_iteration
        }

        # Save model separately
        if self.is_fitted:
            self.model.save_model(path.replace('.joblib', '.json'))

        joblib.dump(model_data, path)
        print(f"Model saved to {path}")

    def load(self, path: str) -> 'XGBoostSepsisModel':
        """Load model from disk."""
        model_data = joblib.load(path)

        self.params = model_data['params']
        self.feature_columns = model_data['feature_columns']
        self.is_fitted = model_data['is_fitted']
        self.best_iteration = model_data['best_iteration']

        # Load XGBoost model
        if self.is_fitted:
            self.model = xgb.XGBClassifier(**self.params)
            self.model.load_model(path.replace('.joblib', '.json'))

        print(f"Model loaded from {path}")
        return self


def train_xgboost_model(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_columns: List[str],
    target_column: str = 'sepsis_label',
    tune_hyperparameters: bool = False
) -> Tuple[XGBoostSepsisModel, Dict]:
    """
    Train XGBoost model with evaluation.

    Args:
        train_df: Training dataframe
        val_df: Validation dataframe
        test_df: Test dataframe
        feature_columns: List of feature columns
        target_column: Name of target column
        tune_hyperparameters: Whether to perform hyperparameter tuning

    Returns:
        Tuple of (model, metrics_dict)
    """
    from src.evaluation.metrics import SepsisMetrics

    y_train = train_df[target_column].values
    y_val = val_df[target_column].values
    y_test = test_df[target_column].values

    metrics_calculator = SepsisMetrics()

    print("\n" + "=" * 50)
    print("Training XGBoost Model")
    print("=" * 50)

    model = XGBoostSepsisModel()

    # Optional hyperparameter tuning
    if tune_hyperparameters:
        print("\nTuning hyperparameters...")
        tune_results = model.tune_hyperparameters(
            train_df, y_train, feature_columns
        )

    # Train with early stopping using validation set
    model.fit(
        train_df,
        y_train,
        feature_columns,
        eval_set=(val_df, y_val),
        early_stopping_rounds=20
    )

    # Evaluate on validation set
    print("\n--- Validation Results ---")
    y_prob_val = model.predict_proba(val_df)
    val_metrics = metrics_calculator.evaluate_model(y_val, y_prob_val, val_df)
    metrics_calculator.print_evaluation_report(val_metrics, "XGBoost (Validation)")

    # Evaluate on test set
    print("\n--- Test Results ---")
    y_prob_test = model.predict_proba(test_df)
    test_metrics = metrics_calculator.evaluate_model(y_test, y_prob_test, test_df)
    metrics_calculator.print_evaluation_report(test_metrics, "XGBoost (Test)")

    # Print top features
    print("\n--- Top 15 Important Features ---")
    importance = model.get_feature_importance()
    print(importance.head(15).to_string(index=False))

    return model, {
        'validation': val_metrics,
        'test': test_metrics
    }


def main():
    """Train and evaluate XGBoost model."""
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

    # Train model
    model, metrics = train_xgboost_model(
        train_df, val_df, test_df, feature_cols,
        tune_hyperparameters=False  # Set to True for production
    )

    # Save model
    model.save("models/xgboost.joblib")
    preprocessor.save_preprocessor()

    print("\nXGBoost model trained and saved!")


if __name__ == "__main__":
    main()
