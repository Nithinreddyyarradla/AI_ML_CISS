"""
Baseline Models for Sepsis Prediction

Implements:
- Logistic Regression with L2 regularization
- Random Forest classifier

These serve as baseline comparisons for more advanced models.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Any
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score, GridSearchCV
import joblib
from pathlib import Path
import yaml
from abc import ABC, abstractmethod


class BaseModel(ABC):
    """Abstract base class for sepsis prediction models."""

    def __init__(self, config_path: str = "config/config.yaml"):
        """Initialize model with configuration."""
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)

        self.model = None
        self.feature_columns: List[str] = []
        self.is_fitted = False

    @abstractmethod
    def fit(
        self,
        X: pd.DataFrame,
        y: np.ndarray,
        feature_columns: List[str]
    ) -> 'BaseModel':
        """Fit the model to training data."""
        pass

    @abstractmethod
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Predict probabilities for input data."""
        pass

    def predict(self, X: pd.DataFrame, threshold: float = 0.5) -> np.ndarray:
        """Predict binary labels using threshold."""
        probas = self.predict_proba(X)
        return (probas >= threshold).astype(int)

    def save(self, path: str) -> None:
        """Save model to disk."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({
            'model': self.model,
            'feature_columns': self.feature_columns,
            'is_fitted': self.is_fitted
        }, path)
        print(f"Model saved to {path}")

    def load(self, path: str) -> 'BaseModel':
        """Load model from disk."""
        data = joblib.load(path)
        self.model = data['model']
        self.feature_columns = data['feature_columns']
        self.is_fitted = data['is_fitted']
        print(f"Model loaded from {path}")
        return self

    def get_feature_importance(self) -> Optional[pd.DataFrame]:
        """Get feature importance (if available)."""
        return None


class LogisticRegressionModel(BaseModel):
    """
    Logistic Regression model for sepsis prediction.

    Uses L2 regularization and handles class imbalance
    through class weights.
    """

    def __init__(self, config_path: str = "config/config.yaml"):
        """Initialize Logistic Regression model."""
        super().__init__(config_path)

        lr_config = self.config['training']['logistic_regression']

        self.model = LogisticRegression(
            C=lr_config['C'],
            max_iter=lr_config['max_iter'],
            class_weight=lr_config['class_weight'],
            solver='lbfgs',
            random_state=self.config['training']['random_state']
        )

    def fit(
        self,
        X: pd.DataFrame,
        y: np.ndarray,
        feature_columns: List[str]
    ) -> 'LogisticRegressionModel':
        """
        Fit Logistic Regression model.

        Args:
            X: Feature dataframe
            y: Target labels
            feature_columns: List of feature column names to use
        """
        self.feature_columns = feature_columns
        X_train = X[feature_columns].values

        print(f"Training Logistic Regression on {X_train.shape[0]} samples, {X_train.shape[1]} features")

        self.model.fit(X_train, y)
        self.is_fitted = True

        print(f"Training complete. Coefficients shape: {self.model.coef_.shape}")

        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Predict probability of sepsis."""
        if not self.is_fitted:
            raise ValueError("Model must be fitted before prediction")

        X_pred = X[self.feature_columns].values
        return self.model.predict_proba(X_pred)[:, 1]

    def get_feature_importance(self) -> pd.DataFrame:
        """Get feature coefficients as importance measure."""
        if not self.is_fitted:
            return None

        importance = pd.DataFrame({
            'feature': self.feature_columns,
            'coefficient': self.model.coef_[0],
            'abs_coefficient': np.abs(self.model.coef_[0])
        })

        return importance.sort_values('abs_coefficient', ascending=False)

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


class RandomForestModel(BaseModel):
    """
    Random Forest model for sepsis prediction.

    Provides better handling of non-linear relationships
    and natural feature importance.
    """

    def __init__(self, config_path: str = "config/config.yaml"):
        """Initialize Random Forest model."""
        super().__init__(config_path)

        rf_config = self.config['training']['random_forest']

        self.model = RandomForestClassifier(
            n_estimators=rf_config['n_estimators'],
            max_depth=rf_config['max_depth'],
            min_samples_split=rf_config['min_samples_split'],
            class_weight=rf_config['class_weight'],
            random_state=self.config['training']['random_state'],
            n_jobs=-1
        )

    def fit(
        self,
        X: pd.DataFrame,
        y: np.ndarray,
        feature_columns: List[str]
    ) -> 'RandomForestModel':
        """
        Fit Random Forest model.

        Args:
            X: Feature dataframe
            y: Target labels
            feature_columns: List of feature column names to use
        """
        self.feature_columns = feature_columns
        X_train = X[feature_columns].values

        print(f"Training Random Forest on {X_train.shape[0]} samples, {X_train.shape[1]} features")

        self.model.fit(X_train, y)
        self.is_fitted = True

        print(f"Training complete. Number of trees: {len(self.model.estimators_)}")

        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Predict probability of sepsis."""
        if not self.is_fitted:
            raise ValueError("Model must be fitted before prediction")

        X_pred = X[self.feature_columns].values
        return self.model.predict_proba(X_pred)[:, 1]

    def get_feature_importance(self) -> pd.DataFrame:
        """Get feature importance from Random Forest."""
        if not self.is_fitted:
            return None

        importance = pd.DataFrame({
            'feature': self.feature_columns,
            'importance': self.model.feature_importances_
        })

        return importance.sort_values('importance', ascending=False)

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
        param_grid: Optional[Dict] = None
    ) -> Dict[str, Any]:
        """
        Tune hyperparameters using GridSearchCV.

        Args:
            X: Feature dataframe
            y: Target labels
            feature_columns: Feature column names
            param_grid: Optional custom parameter grid

        Returns:
            Dictionary with best parameters and score
        """
        if param_grid is None:
            param_grid = {
                'n_estimators': [50, 100, 200],
                'max_depth': [5, 10, 15, None],
                'min_samples_split': [2, 5, 10]
            }

        X_train = X[feature_columns].values

        grid_search = GridSearchCV(
            RandomForestClassifier(
                class_weight='balanced',
                random_state=self.config['training']['random_state'],
                n_jobs=-1
            ),
            param_grid,
            cv=3,
            scoring='roc_auc',
            verbose=1
        )

        grid_search.fit(X_train, y)

        print(f"Best parameters: {grid_search.best_params_}")
        print(f"Best AUROC: {grid_search.best_score_:.4f}")

        # Update model with best parameters
        self.model = grid_search.best_estimator_

        return {
            'best_params': grid_search.best_params_,
            'best_score': grid_search.best_score_
        }


def train_baseline_models(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    feature_columns: List[str],
    target_column: str = 'sepsis_label'
) -> Tuple[LogisticRegressionModel, RandomForestModel, Dict]:
    """
    Train both baseline models and return them with validation metrics.

    Args:
        train_df: Training dataframe
        val_df: Validation dataframe
        feature_columns: List of feature columns
        target_column: Name of target column

    Returns:
        Tuple of (lr_model, rf_model, metrics_dict)
    """
    from src.evaluation.metrics import SepsisMetrics

    X_train = train_df[feature_columns]
    y_train = train_df[target_column].values

    X_val = val_df[feature_columns]
    y_val = val_df[target_column].values

    metrics_calculator = SepsisMetrics()
    results = {}

    # Train Logistic Regression
    print("\n" + "=" * 50)
    print("Training Logistic Regression")
    print("=" * 50)

    lr_model = LogisticRegressionModel()
    lr_model.fit(train_df, y_train, feature_columns)

    y_prob_lr = lr_model.predict_proba(val_df)
    lr_metrics = metrics_calculator.evaluate_model(y_val, y_prob_lr, val_df)
    metrics_calculator.print_evaluation_report(lr_metrics, "Logistic Regression")
    results['logistic_regression'] = lr_metrics

    # Train Random Forest
    print("\n" + "=" * 50)
    print("Training Random Forest")
    print("=" * 50)

    rf_model = RandomForestModel()
    rf_model.fit(train_df, y_train, feature_columns)

    y_prob_rf = rf_model.predict_proba(val_df)
    rf_metrics = metrics_calculator.evaluate_model(y_val, y_prob_rf, val_df)
    metrics_calculator.print_evaluation_report(rf_metrics, "Random Forest")
    results['random_forest'] = rf_metrics

    # Print feature importance comparison
    print("\n" + "=" * 50)
    print("Top 10 Features")
    print("=" * 50)

    print("\nLogistic Regression (by coefficient magnitude):")
    print(lr_model.get_feature_importance().head(10).to_string(index=False))

    print("\nRandom Forest (by importance):")
    print(rf_model.get_feature_importance().head(10).to_string(index=False))

    return lr_model, rf_model, results


def main():
    """Train and evaluate baseline models."""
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

    # Train models
    lr_model, rf_model, results = train_baseline_models(
        train_df, val_df, feature_cols
    )

    # Save models
    lr_model.save("models/logistic_regression.joblib")
    rf_model.save("models/random_forest.joblib")
    preprocessor.save_preprocessor()

    print("\nBaseline models trained and saved!")


if __name__ == "__main__":
    main()
