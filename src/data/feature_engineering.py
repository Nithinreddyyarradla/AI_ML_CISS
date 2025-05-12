"""
Feature Engineering for Sepsis Prediction

Extracts temporal features from time-series ICU data:
- Rolling statistics (mean, std, min, max)
- Trend indicators (slope, acceleration)
- Volatility measures
- SOFA score components
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from scipy import stats
import yaml


class FeatureEngineer:
    """
    Extracts temporal features from ICU time-series data.

    Creates clinically relevant features for sepsis prediction including
    rolling statistics, trends, and severity scores.
    """

    VITAL_COLUMNS = [
        'heart_rate', 'systolic_bp', 'diastolic_bp', 'map',
        'temperature', 'respiratory_rate', 'spo2'
    ]

    LAB_COLUMNS = ['lactate', 'wbc', 'creatinine', 'platelets', 'bilirubin']

    def __init__(self, config_path: str = "config/config.yaml"):
        """Initialize feature engineer with configuration."""
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)

        self.feature_config = self.config['features']
        self.rolling_windows = self.feature_config['rolling_windows_hours']
        self.statistics = self.feature_config['statistics']

    def compute_rolling_features(
        self,
        df: pd.DataFrame,
        columns: List[str]
    ) -> pd.DataFrame:
        """
        Compute rolling window statistics for specified columns.

        For each column and window size, computes:
        - Mean, std, min, max
        - Optionally: slope (trend)
        """
        df = df.copy()

        for col in columns:
            if col not in df.columns:
                continue

            for window in self.rolling_windows:
                # Group by patient and compute rolling stats
                grouped = df.groupby('patient_id')[col]

                # Basic statistics
                if 'mean' in self.statistics:
                    df[f'{col}_mean_{window}h'] = grouped.transform(
                        lambda x: x.rolling(window=window, min_periods=1).mean()
                    )

                if 'std' in self.statistics:
                    df[f'{col}_std_{window}h'] = grouped.transform(
                        lambda x: x.rolling(window=window, min_periods=1).std()
                    )
                    # Fill NaN std (from single values) with 0
                    df[f'{col}_std_{window}h'] = df[f'{col}_std_{window}h'].fillna(0)

                if 'min' in self.statistics:
                    df[f'{col}_min_{window}h'] = grouped.transform(
                        lambda x: x.rolling(window=window, min_periods=1).min()
                    )

                if 'max' in self.statistics:
                    df[f'{col}_max_{window}h'] = grouped.transform(
                        lambda x: x.rolling(window=window, min_periods=1).max()
                    )

        return df

    def compute_trend_features(
        self,
        df: pd.DataFrame,
        columns: List[str]
    ) -> pd.DataFrame:
        """
        Compute trend (slope) features using linear regression over rolling windows.

        Positive slope indicates increasing values, negative indicates decreasing.
        """
        df = df.copy()

        if 'slope' not in self.statistics:
            return df

        for col in columns:
            if col not in df.columns:
                continue

            for window in self.rolling_windows:
                # Compute slope for each patient
                slopes = []

                for patient_id in df['patient_id'].unique():
                    patient_data = df[df['patient_id'] == patient_id][col].values
                    patient_slopes = np.zeros(len(patient_data))

                    for i in range(len(patient_data)):
                        start_idx = max(0, i - window + 1)
                        window_data = patient_data[start_idx:i + 1]

                        if len(window_data) >= 2:
                            x = np.arange(len(window_data))
                            slope, _, _, _, _ = stats.linregress(x, window_data)
                            patient_slopes[i] = slope
                        else:
                            patient_slopes[i] = 0

                    slopes.extend(patient_slopes)

                df[f'{col}_slope_{window}h'] = slopes

        return df

    def compute_volatility_features(
        self,
        df: pd.DataFrame,
        columns: List[str]
    ) -> pd.DataFrame:
        """
        Compute volatility features (coefficient of variation, range).

        High volatility may indicate instability and increased sepsis risk.
        """
        df = df.copy()

        for col in columns:
            if col not in df.columns:
                continue

            for window in self.rolling_windows:
                grouped = df.groupby('patient_id')[col]

                # Coefficient of variation (std/mean)
                mean = grouped.transform(
                    lambda x: x.rolling(window=window, min_periods=1).mean()
                )
                std = grouped.transform(
                    lambda x: x.rolling(window=window, min_periods=1).std()
                )
                df[f'{col}_cv_{window}h'] = (std / mean.replace(0, np.nan)).fillna(0)

                # Range (max - min)
                min_val = grouped.transform(
                    lambda x: x.rolling(window=window, min_periods=1).min()
                )
                max_val = grouped.transform(
                    lambda x: x.rolling(window=window, min_periods=1).max()
                )
                df[f'{col}_range_{window}h'] = max_val - min_val

        return df

    def compute_change_features(
        self,
        df: pd.DataFrame,
        columns: List[str]
    ) -> pd.DataFrame:
        """
        Compute change from baseline (first measurement) and from previous.
        """
        df = df.copy()

        for col in columns:
            if col not in df.columns:
                continue

            grouped = df.groupby('patient_id')[col]

            # Change from previous measurement
            df[f'{col}_delta'] = grouped.diff().fillna(0)

            # Change from baseline (first measurement)
            baseline = grouped.transform('first')
            df[f'{col}_from_baseline'] = df[col] - baseline

            # Percent change from previous
            df[f'{col}_pct_change'] = grouped.pct_change().fillna(0)
            # Clip extreme values
            df[f'{col}_pct_change'] = df[f'{col}_pct_change'].clip(-5, 5)

        return df

    def compute_sofa_components(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Compute SOFA (Sequential Organ Failure Assessment) score components.

        SOFA score is a clinical score to assess organ dysfunction.
        Higher scores indicate greater organ dysfunction and sepsis severity.
        """
        df = df.copy()

        # Respiratory component (based on SpO2 as proxy for PaO2/FiO2)
        # Simplified: SpO2 < 90 = 3, < 93 = 2, < 96 = 1, else 0
        df['sofa_resp'] = pd.cut(
            df['spo2'],
            bins=[-np.inf, 90, 93, 96, np.inf],
            labels=[3, 2, 1, 0]
        ).astype(float).fillna(0)

        # Cardiovascular component (based on MAP)
        # MAP < 70 = 1, using vasopressors would be higher
        df['sofa_cardio'] = (df['map'] < 70).astype(int)

        # Renal component (based on creatinine)
        # Cr 1.2-1.9 = 1, 2.0-3.4 = 2, 3.5-4.9 = 3, >= 5 = 4
        df['sofa_renal'] = pd.cut(
            df['creatinine'],
            bins=[-np.inf, 1.2, 2.0, 3.5, 5.0, np.inf],
            labels=[0, 1, 2, 3, 4]
        ).astype(float).fillna(0)

        # Hepatic component (based on bilirubin)
        # Bili 1.2-1.9 = 1, 2.0-5.9 = 2, 6.0-11.9 = 3, >= 12 = 4
        df['sofa_hepatic'] = pd.cut(
            df['bilirubin'],
            bins=[-np.inf, 1.2, 2.0, 6.0, 12.0, np.inf],
            labels=[0, 1, 2, 3, 4]
        ).astype(float).fillna(0)

        # Coagulation component (based on platelets)
        # Plt < 50 = 3, < 100 = 2, < 150 = 1, else 0
        df['sofa_coag'] = pd.cut(
            df['platelets'],
            bins=[-np.inf, 50, 100, 150, np.inf],
            labels=[3, 2, 1, 0]
        ).astype(float).fillna(0)

        # Total SOFA score (excluding neurological component)
        df['sofa_score'] = (
            df['sofa_resp'] + df['sofa_cardio'] + df['sofa_renal'] +
            df['sofa_hepatic'] + df['sofa_coag']
        )

        return df

    def compute_sirs_criteria(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Compute SIRS (Systemic Inflammatory Response Syndrome) criteria.

        SIRS is met with 2+ of:
        - Temperature > 38°C or < 36°C
        - Heart rate > 90 bpm
        - Respiratory rate > 20/min
        - WBC > 12 or < 4
        """
        df = df.copy()

        # Individual criteria
        df['sirs_temp'] = ((df['temperature'] > 38) | (df['temperature'] < 36)).astype(int)
        df['sirs_hr'] = (df['heart_rate'] > 90).astype(int)
        df['sirs_rr'] = (df['respiratory_rate'] > 20).astype(int)
        df['sirs_wbc'] = ((df['wbc'] > 12) | (df['wbc'] < 4)).astype(int)

        # Total SIRS score
        df['sirs_score'] = df['sirs_temp'] + df['sirs_hr'] + df['sirs_rr'] + df['sirs_wbc']

        # SIRS positive (>= 2 criteria)
        df['sirs_positive'] = (df['sirs_score'] >= 2).astype(int)

        return df

    def compute_qsofa_score(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Compute qSOFA (quick SOFA) score.

        qSOFA criteria (1 point each):
        - Respiratory rate >= 22/min
        - Altered mentation (not available, skip)
        - Systolic BP <= 100 mmHg
        """
        df = df.copy()

        df['qsofa_rr'] = (df['respiratory_rate'] >= 22).astype(int)
        df['qsofa_sbp'] = (df['systolic_bp'] <= 100).astype(int)

        # qSOFA score (2 of 3 components, excluding mental status)
        df['qsofa_score'] = df['qsofa_rr'] + df['qsofa_sbp']

        return df

    def compute_interaction_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Compute interaction features between key variables.
        """
        df = df.copy()

        # Shock index (HR / SBP) - elevated in septic shock
        df['shock_index'] = df['heart_rate'] / df['systolic_bp'].replace(0, np.nan)
        df['shock_index'] = df['shock_index'].fillna(df['shock_index'].median())

        # Modified shock index (HR / MAP)
        df['modified_shock_index'] = df['heart_rate'] / df['map'].replace(0, np.nan)
        df['modified_shock_index'] = df['modified_shock_index'].fillna(
            df['modified_shock_index'].median()
        )

        # Lactate to creatinine ratio
        df['lactate_creatinine_ratio'] = df['lactate'] / df['creatinine'].replace(0, np.nan)
        df['lactate_creatinine_ratio'] = df['lactate_creatinine_ratio'].fillna(
            df['lactate_creatinine_ratio'].median()
        )

        return df

    def engineer_features(
        self,
        df: pd.DataFrame,
        include_trends: bool = True,
        include_volatility: bool = True,
        include_scores: bool = True
    ) -> Tuple[pd.DataFrame, List[str]]:
        """
        Run the complete feature engineering pipeline.

        Args:
            df: Input dataframe with vitals and labs
            include_trends: Whether to compute trend features
            include_volatility: Whether to compute volatility features
            include_scores: Whether to compute clinical scores (SOFA, SIRS, qSOFA)

        Returns:
            Tuple of (engineered dataframe, list of new feature columns)
        """
        original_cols = set(df.columns)

        # Rolling statistics for vitals and labs
        print("Computing rolling statistics...")
        df = self.compute_rolling_features(df, self.VITAL_COLUMNS + self.LAB_COLUMNS)

        # Trend features
        if include_trends:
            print("Computing trend features...")
            df = self.compute_trend_features(df, self.VITAL_COLUMNS + self.LAB_COLUMNS)

        # Volatility features
        if include_volatility:
            print("Computing volatility features...")
            df = self.compute_volatility_features(df, self.VITAL_COLUMNS)

        # Change features
        print("Computing change features...")
        df = self.compute_change_features(df, self.VITAL_COLUMNS + self.LAB_COLUMNS)

        # Clinical scores
        if include_scores:
            print("Computing clinical scores...")
            df = self.compute_sofa_components(df)
            df = self.compute_sirs_criteria(df)
            df = self.compute_qsofa_score(df)

        # Interaction features
        print("Computing interaction features...")
        df = self.compute_interaction_features(df)

        # Get list of new feature columns
        new_cols = list(set(df.columns) - original_cols)

        print(f"Created {len(new_cols)} new features")

        return df, new_cols

    def get_feature_groups(self) -> Dict[str, List[str]]:
        """
        Get feature column names organized by group.

        Useful for feature importance analysis and selection.
        """
        groups = {
            'vitals': self.VITAL_COLUMNS.copy(),
            'labs': self.LAB_COLUMNS.copy(),
            'rolling_mean': [],
            'rolling_std': [],
            'rolling_minmax': [],
            'trends': [],
            'volatility': [],
            'changes': [],
            'scores': ['sofa_score', 'sirs_score', 'qsofa_score'],
            'interactions': ['shock_index', 'modified_shock_index', 'lactate_creatinine_ratio']
        }

        for col in self.VITAL_COLUMNS + self.LAB_COLUMNS:
            for window in self.rolling_windows:
                groups['rolling_mean'].append(f'{col}_mean_{window}h')
                groups['rolling_std'].append(f'{col}_std_{window}h')
                groups['rolling_minmax'].extend([
                    f'{col}_min_{window}h', f'{col}_max_{window}h'
                ])
                if 'slope' in self.statistics:
                    groups['trends'].append(f'{col}_slope_{window}h')

            for window in self.rolling_windows:
                groups['volatility'].extend([
                    f'{col}_cv_{window}h', f'{col}_range_{window}h'
                ])

            groups['changes'].extend([
                f'{col}_delta', f'{col}_from_baseline', f'{col}_pct_change'
            ])

        return groups


def main():
    """Test feature engineering pipeline."""
    from preprocessor import DataPreprocessor

    # Load and preprocess data
    preprocessor = DataPreprocessor()
    demographics, vitals, labs = preprocessor.load_data()
    merged = preprocessor.merge_data(demographics, vitals, labs)
    merged = preprocessor.impute_missing_values(merged)

    # Engineer features
    engineer = FeatureEngineer()
    engineered, new_features = engineer.engineer_features(merged)

    print(f"\nOriginal shape: {merged.shape}")
    print(f"Engineered shape: {engineered.shape}")
    print(f"\nNew features ({len(new_features)}):")

    # Show sample of new features
    feature_groups = engineer.get_feature_groups()
    for group, features in feature_groups.items():
        available = [f for f in features if f in engineered.columns]
        print(f"  {group}: {len(available)} features")


if __name__ == "__main__":
    main()
