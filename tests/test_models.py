"""
Unit Tests for Sepsis Prediction Models

Tests data generation, preprocessing, and model training pipelines.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest
import numpy as np
import pandas as pd


class TestSyntheticGenerator:
    """Tests for synthetic data generation."""

    def test_generator_creates_data(self):
        """Test that generator creates valid dataframes."""
        from src.data.synthetic_generator import SyntheticICUDataGenerator

        generator = SyntheticICUDataGenerator()

        # Override config for smaller test
        generator.data_config['n_patients'] = 10
        generator.data_config['sepsis_prevalence'] = 0.2

        demographics, vitals, labs = generator.generate_dataset()

        assert len(demographics) == 10
        assert len(vitals) > 0
        assert len(labs) > 0

    def test_sepsis_prevalence(self):
        """Test that sepsis prevalence is approximately correct."""
        from src.data.synthetic_generator import SyntheticICUDataGenerator

        generator = SyntheticICUDataGenerator()
        generator.data_config['n_patients'] = 100
        generator.data_config['sepsis_prevalence'] = 0.1

        demographics, _, _ = generator.generate_dataset()

        sepsis_rate = demographics['has_sepsis'].mean()
        assert 0.05 <= sepsis_rate <= 0.15  # Allow some variance


class TestPreprocessor:
    """Tests for data preprocessing."""

    @pytest.fixture
    def sample_data(self):
        """Create sample data for testing."""
        n = 100
        return pd.DataFrame({
            'patient_id': np.repeat(range(10), 10),
            'hour': np.tile(range(10), 10),
            'heart_rate': np.random.normal(80, 15, n),
            'temperature': np.random.normal(37, 0.5, n),
            'systolic_bp': np.random.normal(120, 15, n),
            'lactate': np.random.uniform(0.5, 3, n),
            'sepsis_label': np.random.binomial(1, 0.1, n)
        })

    def test_imputation(self, sample_data):
        """Test missing value imputation."""
        from src.data.preprocessor import DataPreprocessor

        # Add missing values
        sample_data.loc[0:5, 'heart_rate'] = np.nan

        preprocessor = DataPreprocessor()
        imputed = preprocessor.impute_missing_values(sample_data)

        assert imputed['heart_rate'].isna().sum() == 0

    def test_normalization(self, sample_data):
        """Test feature normalization."""
        from src.data.preprocessor import DataPreprocessor

        preprocessor = DataPreprocessor()
        preprocessor.VITAL_COLUMNS = ['heart_rate', 'temperature', 'systolic_bp']
        preprocessor.LAB_COLUMNS = ['lactate']

        # Need to add required columns
        sample_data['age'] = 60
        sample_data['bmi'] = 25

        normalized = preprocessor.normalize_features(sample_data.copy(), fit=True)

        # Check that values are standardized (mean ~0, std ~1)
        assert abs(normalized['heart_rate'].mean()) < 0.5


class TestMetrics:
    """Tests for evaluation metrics."""

    def test_auroc_calculation(self):
        """Test AUROC calculation."""
        from src.evaluation.metrics import SepsisMetrics

        metrics = SepsisMetrics()

        y_true = np.array([0, 0, 1, 1])
        y_prob = np.array([0.1, 0.4, 0.6, 0.9])

        auroc = metrics.compute_auroc(y_true, y_prob)
        assert 0.9 <= auroc <= 1.0  # Should be high for this example

    def test_confusion_matrix_metrics(self):
        """Test confusion matrix metrics."""
        from src.evaluation.metrics import SepsisMetrics

        metrics = SepsisMetrics()

        y_true = np.array([0, 0, 1, 1])
        y_pred = np.array([0, 1, 0, 1])

        cm_metrics = metrics.compute_confusion_matrix_metrics(y_true, y_pred)

        assert cm_metrics['true_positives'] == 1
        assert cm_metrics['true_negatives'] == 1
        assert cm_metrics['false_positives'] == 1
        assert cm_metrics['false_negatives'] == 1
        assert cm_metrics['sensitivity'] == 0.5


class TestModels:
    """Tests for model training."""

    @pytest.fixture
    def training_data(self):
        """Create training data."""
        n = 200
        np.random.seed(42)

        X = pd.DataFrame({
            'feature1': np.random.normal(0, 1, n),
            'feature2': np.random.normal(0, 1, n),
            'feature3': np.random.normal(0, 1, n),
            'sepsis_label': np.random.binomial(1, 0.2, n)
        })

        return X

    def test_logistic_regression(self, training_data):
        """Test Logistic Regression training."""
        from src.models.baseline import LogisticRegressionModel

        model = LogisticRegressionModel()
        feature_cols = ['feature1', 'feature2', 'feature3']
        y = training_data['sepsis_label'].values

        model.fit(training_data, y, feature_cols)

        assert model.is_fitted
        assert len(model.feature_columns) == 3

        # Test prediction
        probs = model.predict_proba(training_data)
        assert len(probs) == len(training_data)
        assert all(0 <= p <= 1 for p in probs)

    def test_random_forest(self, training_data):
        """Test Random Forest training."""
        from src.models.baseline import RandomForestModel

        model = RandomForestModel()
        feature_cols = ['feature1', 'feature2', 'feature3']
        y = training_data['sepsis_label'].values

        model.fit(training_data, y, feature_cols)

        assert model.is_fitted

        # Test feature importance
        importance = model.get_feature_importance()
        assert importance is not None
        assert len(importance) == 3

    def test_xgboost(self, training_data):
        """Test XGBoost training."""
        from src.models.xgboost_model import XGBoostSepsisModel

        model = XGBoostSepsisModel()
        feature_cols = ['feature1', 'feature2', 'feature3']
        y = training_data['sepsis_label'].values

        model.fit(training_data, y, feature_cols)

        assert model.is_fitted

        # Test prediction
        probs = model.predict_proba(training_data)
        assert len(probs) == len(training_data)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
