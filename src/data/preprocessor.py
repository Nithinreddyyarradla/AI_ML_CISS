"""
Data Preprocessing Pipeline for Sepsis Prediction

Handles:
- Missing value imputation
- Data normalization
- Train/validation/test splitting with temporal awareness
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
import joblib
from pathlib import Path
import yaml


class DataPreprocessor:
    """
    Preprocesses ICU data for sepsis prediction models.

    Handles missing values, normalization, and data splitting while
    maintaining temporal integrity (no data leakage).
    """

    VITAL_COLUMNS = [
        'heart_rate', 'systolic_bp', 'diastolic_bp', 'map',
        'temperature', 'respiratory_rate', 'spo2'
    ]

    LAB_COLUMNS = ['lactate', 'wbc', 'creatinine', 'platelets', 'bilirubin']

    def __init__(self, config_path: str = "config/config.yaml"):
        """Initialize preprocessor with configuration."""
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)

        self.scaler = StandardScaler()
        self.label_encoders: Dict[str, LabelEncoder] = {}
        self.feature_columns: List[str] = []
        self.fitted = False

    def load_data(
        self,
        data_dir: str = "data/synthetic"
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Load the synthetic dataset."""
        data_path = Path(data_dir)

        demographics = pd.read_csv(data_path / 'demographics.csv')
        vitals = pd.read_csv(data_path / 'vitals.csv')
        labs = pd.read_csv(data_path / 'labs.csv')

        # Convert timestamps
        vitals['timestamp'] = pd.to_datetime(vitals['timestamp'])
        labs['timestamp'] = pd.to_datetime(labs['timestamp'])

        return demographics, vitals, labs

    def merge_data(
        self,
        demographics: pd.DataFrame,
        vitals: pd.DataFrame,
        labs: pd.DataFrame
    ) -> pd.DataFrame:
        """
        Merge demographics, vitals, and labs into a single dataframe.

        Labs are forward-filled to match vitals frequency since labs
        are typically measured less frequently.
        """
        # Merge vitals with demographics
        merged = vitals.merge(
            demographics[['patient_id', 'age', 'gender', 'bmi', 'comorbidities', 'has_sepsis']],
            on='patient_id',
            how='left'
        )

        # Merge with labs (using nearest previous lab value)
        merged = merged.merge(
            labs[['patient_id', 'hour'] + self.LAB_COLUMNS],
            on=['patient_id', 'hour'],
            how='left'
        )

        # Forward fill labs within each patient
        for col in self.LAB_COLUMNS:
            merged[col] = merged.groupby('patient_id')[col].ffill()

        return merged

    def impute_missing_values(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Impute missing values using clinically appropriate methods.

        Strategy:
        - Forward fill within patient (most recent value)
        - Then backward fill (for initial values)
        - Finally fill with population median
        """
        df = df.copy()

        numeric_cols = self.VITAL_COLUMNS + self.LAB_COLUMNS

        for col in numeric_cols:
            if col in df.columns:
                # Forward fill within patient
                df[col] = df.groupby('patient_id')[col].ffill()
                # Backward fill for initial missing values
                df[col] = df.groupby('patient_id')[col].bfill()
                # Fill remaining with median
                df[col] = df[col].fillna(df[col].median())

        return df

    def encode_categorical(self, df: pd.DataFrame) -> pd.DataFrame:
        """Encode categorical variables."""
        df = df.copy()

        # Encode gender
        if 'gender' in df.columns:
            if 'gender' not in self.label_encoders:
                self.label_encoders['gender'] = LabelEncoder()
                df['gender_encoded'] = self.label_encoders['gender'].fit_transform(df['gender'])
            else:
                df['gender_encoded'] = self.label_encoders['gender'].transform(df['gender'])

        # Encode comorbidities as binary features
        if 'comorbidities' in df.columns:
            comorbidity_list = [
                'diabetes', 'hypertension', 'copd', 'ckd', 'chf',
                'cancer', 'immunosuppression', 'liver_disease'
            ]
            for comorbidity in comorbidity_list:
                df[f'comorbidity_{comorbidity}'] = df['comorbidities'].str.contains(
                    comorbidity, case=False, na=False
                ).astype(int)

        return df

    def normalize_features(
        self,
        df: pd.DataFrame,
        fit: bool = True
    ) -> pd.DataFrame:
        """Normalize numeric features using StandardScaler."""
        df = df.copy()

        numeric_cols = self.VITAL_COLUMNS + self.LAB_COLUMNS + ['age', 'bmi']
        cols_to_normalize = [col for col in numeric_cols if col in df.columns]

        if fit:
            df[cols_to_normalize] = self.scaler.fit_transform(df[cols_to_normalize])
            self.fitted = True
        else:
            df[cols_to_normalize] = self.scaler.transform(df[cols_to_normalize])

        return df

    def prepare_features(
        self,
        df: pd.DataFrame,
        include_demographics: bool = True
    ) -> Tuple[pd.DataFrame, List[str]]:
        """
        Prepare final feature set for modeling.

        Returns:
            Tuple of (processed dataframe, list of feature column names)
        """
        feature_cols = []

        # Vital sign features
        feature_cols.extend([col for col in self.VITAL_COLUMNS if col in df.columns])

        # Lab features
        feature_cols.extend([col for col in self.LAB_COLUMNS if col in df.columns])

        # Demographic features
        if include_demographics:
            if 'age' in df.columns:
                feature_cols.append('age')
            if 'bmi' in df.columns:
                feature_cols.append('bmi')
            if 'gender_encoded' in df.columns:
                feature_cols.append('gender_encoded')

            # Comorbidity features
            comorbidity_cols = [col for col in df.columns if col.startswith('comorbidity_')]
            feature_cols.extend(comorbidity_cols)

        self.feature_columns = feature_cols
        return df, feature_cols

    def temporal_train_test_split(
        self,
        df: pd.DataFrame,
        test_size: float = 0.2,
        val_size: float = 0.1
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Split data temporally by patient to prevent data leakage.

        Patients are assigned to train/val/test based on patient_id
        to ensure all timepoints for a patient are in the same split.
        """
        patient_ids = df['patient_id'].unique()
        n_patients = len(patient_ids)

        # Shuffle patients
        np.random.seed(self.config['training']['random_state'])
        np.random.shuffle(patient_ids)

        # Calculate split indices
        n_test = int(n_patients * test_size)
        n_val = int(n_patients * val_size)
        n_train = n_patients - n_test - n_val

        train_patients = patient_ids[:n_train]
        val_patients = patient_ids[n_train:n_train + n_val]
        test_patients = patient_ids[n_train + n_val:]

        train_df = df[df['patient_id'].isin(train_patients)]
        val_df = df[df['patient_id'].isin(val_patients)]
        test_df = df[df['patient_id'].isin(test_patients)]

        print(f"Train: {len(train_patients)} patients, {len(train_df)} samples")
        print(f"Val: {len(val_patients)} patients, {len(val_df)} samples")
        print(f"Test: {len(test_patients)} patients, {len(test_df)} samples")

        return train_df, val_df, test_df

    def preprocess_pipeline(
        self,
        data_dir: str = "data/synthetic"
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, List[str]]:
        """
        Run the full preprocessing pipeline.

        Returns:
            Tuple of (train_df, val_df, test_df, feature_columns)
        """
        # Load data
        print("Loading data...")
        demographics, vitals, labs = self.load_data(data_dir)

        # Merge data
        print("Merging datasets...")
        merged = self.merge_data(demographics, vitals, labs)

        # Impute missing values
        print("Imputing missing values...")
        merged = self.impute_missing_values(merged)

        # Encode categorical variables
        print("Encoding categorical variables...")
        merged = self.encode_categorical(merged)

        # Split data first (before normalization to prevent leakage)
        print("Splitting data...")
        train_df, val_df, test_df = self.temporal_train_test_split(
            merged,
            test_size=self.config['training']['test_size'],
            val_size=self.config['training']['val_size']
        )

        # Normalize (fit on train only)
        print("Normalizing features...")
        train_df = self.normalize_features(train_df, fit=True)
        val_df = self.normalize_features(val_df, fit=False)
        test_df = self.normalize_features(test_df, fit=False)

        # Prepare feature columns
        _, feature_cols = self.prepare_features(train_df)

        return train_df, val_df, test_df, feature_cols

    def save_preprocessor(self, path: str = "models/preprocessor.joblib"):
        """Save the fitted preprocessor for later use."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({
            'scaler': self.scaler,
            'label_encoders': self.label_encoders,
            'feature_columns': self.feature_columns
        }, path)
        print(f"Preprocessor saved to {path}")

    def load_preprocessor(self, path: str = "models/preprocessor.joblib"):
        """Load a fitted preprocessor."""
        data = joblib.load(path)
        self.scaler = data['scaler']
        self.label_encoders = data['label_encoders']
        self.feature_columns = data['feature_columns']
        self.fitted = True
        print(f"Preprocessor loaded from {path}")


def main():
    """Run preprocessing pipeline."""
    preprocessor = DataPreprocessor()
    train_df, val_df, test_df, feature_cols = preprocessor.preprocess_pipeline()

    print(f"\nFeature columns ({len(feature_cols)}):")
    print(feature_cols)

    print(f"\nLabel distribution:")
    print(f"Train: {train_df['sepsis_label'].value_counts().to_dict()}")
    print(f"Val: {val_df['sepsis_label'].value_counts().to_dict()}")
    print(f"Test: {test_df['sepsis_label'].value_counts().to_dict()}")

    # Save preprocessor
    preprocessor.save_preprocessor()


if __name__ == "__main__":
    main()
