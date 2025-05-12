"""
Evaluation Metrics for Sepsis Prediction Models

Includes:
- Standard classification metrics (AUROC, AUPRC, F1, etc.)
- Sepsis-specific metrics (early warning time, false alarm rate)
- Threshold optimization
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from sklearn.metrics import (
    roc_auc_score, precision_recall_curve, average_precision_score,
    confusion_matrix, f1_score, precision_score, recall_score,
    roc_curve, accuracy_score
)
import yaml


class SepsisMetrics:
    """
    Comprehensive evaluation metrics for sepsis prediction models.

    Includes both standard ML metrics and clinically relevant metrics
    specific to early sepsis detection.
    """

    def __init__(self, config_path: str = "config/config.yaml"):
        """Initialize metrics calculator."""
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)

        self.eval_config = self.config['evaluation']

    def compute_auroc(
        self,
        y_true: np.ndarray,
        y_prob: np.ndarray
    ) -> float:
        """Compute Area Under ROC Curve."""
        return roc_auc_score(y_true, y_prob)

    def compute_auprc(
        self,
        y_true: np.ndarray,
        y_prob: np.ndarray
    ) -> float:
        """
        Compute Area Under Precision-Recall Curve.

        More informative than AUROC for imbalanced datasets.
        """
        return average_precision_score(y_true, y_prob)

    def compute_confusion_matrix_metrics(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray
    ) -> Dict[str, float]:
        """
        Compute metrics from confusion matrix.

        Returns sensitivity, specificity, PPV, NPV, and F1.
        """
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

        sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0  # True positive rate
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0  # True negative rate
        ppv = tp / (tp + fp) if (tp + fp) > 0 else 0  # Positive predictive value
        npv = tn / (tn + fn) if (tn + fn) > 0 else 0  # Negative predictive value

        return {
            'true_positives': int(tp),
            'true_negatives': int(tn),
            'false_positives': int(fp),
            'false_negatives': int(fn),
            'sensitivity': sensitivity,
            'specificity': specificity,
            'ppv': ppv,
            'npv': npv,
            'f1_score': f1_score(y_true, y_pred),
            'accuracy': accuracy_score(y_true, y_pred)
        }

    def compute_false_alarm_rate(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray
    ) -> float:
        """
        Compute false alarm rate (false positive rate).

        Critical metric for ICU settings where alarm fatigue is a concern.
        """
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
        return fp / (fp + tn) if (fp + tn) > 0 else 0

    def compute_early_warning_time(
        self,
        df: pd.DataFrame,
        y_pred: np.ndarray,
        hours_to_sepsis_col: str = 'hours_to_sepsis'
    ) -> Dict[str, float]:
        """
        Compute early warning time for sepsis detection.

        Measures how many hours before clinical onset the model detects sepsis.

        Returns:
            Dictionary with mean, median, and percentile early warning times.
        """
        df = df.copy()
        df['predicted'] = y_pred

        # Filter to true sepsis cases where prediction was made before onset
        sepsis_cases = df[
            (df[hours_to_sepsis_col] > 0) &  # Before sepsis onset
            (df['predicted'] == 1)  # Model predicted sepsis
        ]

        if len(sepsis_cases) == 0:
            return {
                'mean_early_warning_hours': 0,
                'median_early_warning_hours': 0,
                'p25_early_warning_hours': 0,
                'p75_early_warning_hours': 0
            }

        # Get earliest detection per patient
        first_detection = sepsis_cases.groupby('patient_id')[hours_to_sepsis_col].max()

        return {
            'mean_early_warning_hours': first_detection.mean(),
            'median_early_warning_hours': first_detection.median(),
            'p25_early_warning_hours': first_detection.quantile(0.25),
            'p75_early_warning_hours': first_detection.quantile(0.75)
        }

    def compute_detection_rate_at_horizon(
        self,
        df: pd.DataFrame,
        y_pred: np.ndarray,
        horizons: List[int] = [6, 8, 10, 12],
        hours_to_sepsis_col: str = 'hours_to_sepsis'
    ) -> Dict[str, float]:
        """
        Compute sepsis detection rate at various time horizons.

        For example, what percentage of sepsis cases are detected
        6 hours, 8 hours, etc. before onset?
        """
        df = df.copy()
        df['predicted'] = y_pred

        results = {}

        for horizon in horizons:
            # Get patients who had sepsis
            sepsis_patients = df[df[hours_to_sepsis_col] >= 0]['patient_id'].unique()

            # For each patient, check if sepsis was detected at or before horizon
            detected = 0

            for patient_id in sepsis_patients:
                patient_data = df[df['patient_id'] == patient_id]

                # Check if there's a positive prediction at >= horizon hours before onset
                early_detections = patient_data[
                    (patient_data[hours_to_sepsis_col] >= horizon) &
                    (patient_data['predicted'] == 1)
                ]

                if len(early_detections) > 0:
                    detected += 1

            detection_rate = detected / len(sepsis_patients) if len(sepsis_patients) > 0 else 0
            results[f'detection_rate_{horizon}h'] = detection_rate

        return results

    def find_optimal_threshold(
        self,
        y_true: np.ndarray,
        y_prob: np.ndarray,
        metric: str = 'f1',
        min_sensitivity: float = 0.0
    ) -> Tuple[float, Dict[str, float]]:
        """
        Find optimal probability threshold for classification.

        Args:
            y_true: True labels
            y_prob: Predicted probabilities
            metric: Metric to optimize ('f1', 'sensitivity', 'specificity', 'balanced')
            min_sensitivity: Minimum required sensitivity constraint

        Returns:
            Tuple of (optimal threshold, metrics at that threshold)
        """
        thresholds = np.arange(0.1, 0.9, 0.01)
        best_threshold = 0.5
        best_score = 0

        for threshold in thresholds:
            y_pred = (y_prob >= threshold).astype(int)

            if np.sum(y_pred) == 0:  # Skip if no positive predictions
                continue

            cm_metrics = self.compute_confusion_matrix_metrics(y_true, y_pred)

            # Check sensitivity constraint
            if cm_metrics['sensitivity'] < min_sensitivity:
                continue

            if metric == 'f1':
                score = cm_metrics['f1_score']
            elif metric == 'sensitivity':
                score = cm_metrics['sensitivity']
            elif metric == 'specificity':
                score = cm_metrics['specificity']
            elif metric == 'balanced':
                score = (cm_metrics['sensitivity'] + cm_metrics['specificity']) / 2
            else:
                score = cm_metrics['f1_score']

            if score > best_score:
                best_score = score
                best_threshold = threshold

        # Compute final metrics at optimal threshold
        y_pred = (y_prob >= best_threshold).astype(int)
        final_metrics = self.compute_confusion_matrix_metrics(y_true, y_pred)
        final_metrics['threshold'] = best_threshold

        return best_threshold, final_metrics

    def evaluate_model(
        self,
        y_true: np.ndarray,
        y_prob: np.ndarray,
        df: Optional[pd.DataFrame] = None,
        threshold: Optional[float] = None
    ) -> Dict[str, float]:
        """
        Comprehensive model evaluation.

        Args:
            y_true: True labels
            y_prob: Predicted probabilities
            df: Dataframe with additional columns for sepsis-specific metrics
            threshold: Classification threshold (if None, optimized)

        Returns:
            Dictionary with all metrics
        """
        results = {}

        # Probability-based metrics
        results['auroc'] = self.compute_auroc(y_true, y_prob)
        results['auprc'] = self.compute_auprc(y_true, y_prob)

        # Find optimal threshold if not provided
        if threshold is None:
            opt_metric = self.eval_config.get('threshold_optimization', 'f1')
            threshold, _ = self.find_optimal_threshold(y_true, y_prob, metric=opt_metric)

        results['threshold'] = threshold

        # Threshold-based metrics
        y_pred = (y_prob >= threshold).astype(int)
        cm_metrics = self.compute_confusion_matrix_metrics(y_true, y_pred)
        results.update(cm_metrics)

        # False alarm rate
        results['false_alarm_rate'] = self.compute_false_alarm_rate(y_true, y_pred)

        # Early warning metrics (if dataframe provided)
        if df is not None and 'hours_to_sepsis' in df.columns:
            early_warning = self.compute_early_warning_time(df, y_pred)
            results.update(early_warning)

            horizons = self.eval_config.get('early_warning_windows_hours', [6, 8, 10, 12])
            detection_rates = self.compute_detection_rate_at_horizon(
                df, y_pred, horizons=horizons
            )
            results.update(detection_rates)

        return results

    def compare_models(
        self,
        models_results: Dict[str, Dict[str, float]],
        metrics_to_compare: List[str] = ['auroc', 'auprc', 'sensitivity', 'f1_score', 'false_alarm_rate']
    ) -> pd.DataFrame:
        """
        Create comparison table for multiple models.

        Args:
            models_results: Dictionary mapping model names to their metrics
            metrics_to_compare: List of metrics to include in comparison

        Returns:
            DataFrame with model comparison
        """
        comparison_data = []

        for model_name, metrics in models_results.items():
            row = {'model': model_name}
            for metric in metrics_to_compare:
                row[metric] = metrics.get(metric, np.nan)
            comparison_data.append(row)

        df = pd.DataFrame(comparison_data)
        df = df.set_index('model')

        return df

    def print_evaluation_report(
        self,
        results: Dict[str, float],
        model_name: str = "Model"
    ) -> None:
        """Print formatted evaluation report."""
        print(f"\n{'=' * 60}")
        print(f"Evaluation Report: {model_name}")
        print('=' * 60)

        print("\n--- Probability Metrics ---")
        print(f"  AUROC: {results.get('auroc', 0):.4f}")
        print(f"  AUPRC: {results.get('auprc', 0):.4f}")

        print(f"\n--- Classification Metrics (threshold={results.get('threshold', 0.5):.2f}) ---")
        print(f"  Sensitivity (Recall): {results.get('sensitivity', 0):.4f}")
        print(f"  Specificity: {results.get('specificity', 0):.4f}")
        print(f"  Precision (PPV): {results.get('ppv', 0):.4f}")
        print(f"  F1 Score: {results.get('f1_score', 0):.4f}")
        print(f"  Accuracy: {results.get('accuracy', 0):.4f}")

        print("\n--- Confusion Matrix ---")
        print(f"  True Positives: {results.get('true_positives', 0)}")
        print(f"  True Negatives: {results.get('true_negatives', 0)}")
        print(f"  False Positives: {results.get('false_positives', 0)}")
        print(f"  False Negatives: {results.get('false_negatives', 0)}")

        print("\n--- Clinical Metrics ---")
        print(f"  False Alarm Rate: {results.get('false_alarm_rate', 0):.4f}")

        if 'mean_early_warning_hours' in results:
            print(f"\n--- Early Warning Time ---")
            print(f"  Mean: {results.get('mean_early_warning_hours', 0):.1f} hours")
            print(f"  Median: {results.get('median_early_warning_hours', 0):.1f} hours")

        # Detection rates at various horizons
        detection_keys = [k for k in results.keys() if k.startswith('detection_rate_')]
        if detection_keys:
            print(f"\n--- Detection Rates ---")
            for key in sorted(detection_keys):
                horizon = key.replace('detection_rate_', '').replace('h', '')
                print(f"  {horizon}h before onset: {results[key]:.2%}")

        print('=' * 60)


def main():
    """Test metrics calculation."""
    # Generate synthetic predictions
    np.random.seed(42)
    n_samples = 1000

    y_true = np.random.binomial(1, 0.1, n_samples)
    y_prob = np.clip(
        y_true * 0.6 + np.random.normal(0.3, 0.2, n_samples),
        0, 1
    )

    # Create test dataframe
    df = pd.DataFrame({
        'patient_id': np.repeat(range(100), 10),
        'hours_to_sepsis': np.tile(np.arange(10, 0, -1), 100) * y_true.reshape(100, 10).max(axis=1).repeat(10)
    })
    df.loc[df['hours_to_sepsis'] == 0, 'hours_to_sepsis'] = -1

    # Evaluate
    metrics = SepsisMetrics()
    results = metrics.evaluate_model(y_true, y_prob, df)
    metrics.print_evaluation_report(results, "Test Model")


if __name__ == "__main__":
    main()
