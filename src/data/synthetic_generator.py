"""
Synthetic ICU Data Generator for Sepsis Prediction

Generates realistic ICU patient data including:
- Patient demographics
- Time-series vital signs
- Laboratory values
- Sepsis labels with onset times

Based on clinical literature and SIRS/qSOFA criteria.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from pathlib import Path
import yaml
from tqdm import tqdm


@dataclass
class PatientDemographics:
    """Patient demographic information."""
    patient_id: int
    age: int
    gender: str
    weight: float  # kg
    height: float  # cm
    comorbidities: List[str]


class SyntheticICUDataGenerator:
    """
    Generates synthetic ICU data for sepsis prediction model training.

    The generator creates realistic patient trajectories with:
    - Normal patients: stable vitals with natural variation
    - Sepsis patients: gradual deterioration leading to sepsis onset
    """

    COMORBIDITIES = [
        "diabetes", "hypertension", "copd", "ckd", "chf",
        "cancer", "immunosuppression", "liver_disease"
    ]

    def __init__(self, config_path: str = "config/config.yaml"):
        """Initialize generator with configuration."""
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)

        self.data_config = self.config['data']
        self.vitals_config = self.config['vitals']
        self.labs_config = self.config['labs']

        np.random.seed(self.data_config['random_seed'])

    def generate_dataset(self) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Generate complete synthetic dataset.

        Returns:
            Tuple of (demographics_df, vitals_df, labs_df)
        """
        n_patients = self.data_config['n_patients']
        sepsis_prevalence = self.data_config['sepsis_prevalence']

        n_sepsis = int(n_patients * sepsis_prevalence)
        n_normal = n_patients - n_sepsis

        print(f"Generating {n_patients} patients ({n_sepsis} sepsis, {n_normal} non-sepsis)")

        all_demographics = []
        all_vitals = []
        all_labs = []

        # Generate sepsis patients
        print("Generating sepsis patients...")
        for i in tqdm(range(n_sepsis)):
            patient_id = i + 1
            demo, vitals, labs = self._generate_patient(patient_id, has_sepsis=True)
            all_demographics.append(demo)
            all_vitals.append(vitals)
            all_labs.append(labs)

        # Generate non-sepsis patients
        print("Generating non-sepsis patients...")
        for i in tqdm(range(n_normal)):
            patient_id = n_sepsis + i + 1
            demo, vitals, labs = self._generate_patient(patient_id, has_sepsis=False)
            all_demographics.append(demo)
            all_vitals.append(vitals)
            all_labs.append(labs)

        demographics_df = pd.DataFrame(all_demographics)
        vitals_df = pd.concat(all_vitals, ignore_index=True)
        labs_df = pd.concat(all_labs, ignore_index=True)

        return demographics_df, vitals_df, labs_df

    def _generate_patient(
        self,
        patient_id: int,
        has_sepsis: bool
    ) -> Tuple[Dict, pd.DataFrame, pd.DataFrame]:
        """Generate data for a single patient."""
        # Generate demographics
        demographics = self._generate_demographics(patient_id, has_sepsis)

        # Determine ICU stay duration
        min_hours = self.data_config['icu_stay_hours']['min']
        max_hours = self.data_config['icu_stay_hours']['max']
        stay_hours = np.random.randint(min_hours, max_hours + 1)

        # For sepsis patients, determine onset time (after first 12 hours)
        sepsis_onset_hour = None
        if has_sepsis:
            # Sepsis onset between hour 12 and stay_hours - 6
            # This ensures we have at least 6 hours of post-onset data
            onset_min = 12
            onset_max = max(stay_hours - 6, onset_min + 1)
            sepsis_onset_hour = np.random.randint(onset_min, onset_max)

        # Generate vitals
        vitals_df = self._generate_vitals(
            patient_id, stay_hours, has_sepsis, sepsis_onset_hour, demographics['age']
        )

        # Generate labs
        labs_df = self._generate_labs(
            patient_id, stay_hours, has_sepsis, sepsis_onset_hour
        )

        # Add sepsis info to demographics
        demographics['has_sepsis'] = has_sepsis
        demographics['sepsis_onset_hour'] = sepsis_onset_hour
        demographics['icu_stay_hours'] = stay_hours

        return demographics, vitals_df, labs_df

    def _generate_demographics(self, patient_id: int, has_sepsis: bool) -> Dict:
        """Generate patient demographics."""
        # Age distribution (sepsis more common in elderly)
        if has_sepsis:
            age = int(np.clip(np.random.normal(65, 15), 18, 95))
        else:
            age = int(np.clip(np.random.normal(55, 18), 18, 95))

        gender = np.random.choice(['M', 'F'], p=[0.55, 0.45])

        # Weight and height based on gender
        if gender == 'M':
            weight = np.clip(np.random.normal(82, 15), 50, 150)
            height = np.clip(np.random.normal(175, 8), 150, 200)
        else:
            weight = np.clip(np.random.normal(68, 14), 40, 130)
            height = np.clip(np.random.normal(162, 7), 140, 185)

        # Comorbidities (more likely with sepsis)
        n_comorbidities_prob = [0.3, 0.3, 0.25, 0.1, 0.05] if not has_sepsis else [0.1, 0.2, 0.3, 0.25, 0.15]
        n_comorbidities = np.random.choice([0, 1, 2, 3, 4], p=n_comorbidities_prob)
        comorbidities = list(np.random.choice(
            self.COMORBIDITIES,
            size=min(n_comorbidities, len(self.COMORBIDITIES)),
            replace=False
        ))

        return {
            'patient_id': patient_id,
            'age': age,
            'gender': gender,
            'weight': round(weight, 1),
            'height': round(height, 1),
            'bmi': round(weight / ((height/100) ** 2), 1),
            'comorbidities': ','.join(comorbidities) if comorbidities else 'none'
        }

    def _generate_vitals(
        self,
        patient_id: int,
        stay_hours: int,
        has_sepsis: bool,
        sepsis_onset_hour: Optional[int],
        age: int
    ) -> pd.DataFrame:
        """Generate time-series vital signs."""
        freq = self.data_config['vitals_frequency_hours']
        n_measurements = stay_hours // freq

        records = []

        for i in range(n_measurements):
            hour = i * freq

            # Calculate sepsis progression factor (0 = normal, 1 = full sepsis)
            if has_sepsis and sepsis_onset_hour is not None:
                hours_before_onset = sepsis_onset_hour - hour
                if hours_before_onset <= 0:
                    # Post-onset: full sepsis effect
                    progression = 1.0
                elif hours_before_onset <= 12:
                    # Pre-onset deterioration (gradual over 12 hours)
                    progression = 1.0 - (hours_before_onset / 12.0)
                else:
                    progression = 0.0
            else:
                progression = 0.0

            # Generate each vital sign
            record = {
                'patient_id': patient_id,
                'hour': hour,
                'timestamp': pd.Timestamp('2024-01-01') + pd.Timedelta(hours=hour)
            }

            # Heart Rate
            hr_config = self.vitals_config['heart_rate']
            base_hr = hr_config['normal_mean'] + (age - 50) * 0.1  # Slight age adjustment
            hr = base_hr + np.random.normal(0, hr_config['normal_std'])
            hr += progression * hr_config['sepsis_increase']
            hr += np.random.normal(0, 3)  # Random noise
            record['heart_rate'] = round(np.clip(hr, 40, 180), 1)

            # Systolic Blood Pressure
            sbp_config = self.vitals_config['systolic_bp']
            sbp = sbp_config['normal_mean'] + np.random.normal(0, sbp_config['normal_std'])
            sbp -= progression * sbp_config['sepsis_decrease']
            sbp += np.random.normal(0, 5)
            record['systolic_bp'] = round(np.clip(sbp, 60, 200), 1)

            # Diastolic Blood Pressure
            dbp_config = self.vitals_config['diastolic_bp']
            dbp = dbp_config['normal_mean'] + np.random.normal(0, dbp_config['normal_std'])
            dbp -= progression * dbp_config['sepsis_decrease']
            dbp += np.random.normal(0, 4)
            record['diastolic_bp'] = round(np.clip(dbp, 40, 120), 1)

            # Mean Arterial Pressure (calculated)
            record['map'] = round((record['systolic_bp'] + 2 * record['diastolic_bp']) / 3, 1)

            # Temperature
            temp_config = self.vitals_config['temperature']
            temp = temp_config['normal_mean'] + np.random.normal(0, temp_config['normal_std'])
            temp += progression * temp_config['sepsis_increase']
            # Some sepsis patients have hypothermia
            if has_sepsis and progression > 0.5 and np.random.random() < 0.15:
                temp = 35.5 + np.random.normal(0, 0.5)
            temp += np.random.normal(0, 0.2)
            record['temperature'] = round(np.clip(temp, 34, 42), 1)

            # Respiratory Rate
            rr_config = self.vitals_config['respiratory_rate']
            rr = rr_config['normal_mean'] + np.random.normal(0, rr_config['normal_std'])
            rr += progression * rr_config['sepsis_increase']
            rr += np.random.normal(0, 1)
            record['respiratory_rate'] = round(np.clip(rr, 8, 40), 1)

            # SpO2
            spo2_config = self.vitals_config['spo2']
            spo2 = spo2_config['normal_mean'] + np.random.normal(0, spo2_config['normal_std'])
            spo2 -= progression * spo2_config['sepsis_decrease']
            spo2 += np.random.normal(0, 0.5)
            record['spo2'] = round(np.clip(spo2, 70, 100), 1)

            # Add sepsis label for this timepoint
            if has_sepsis and sepsis_onset_hour is not None:
                # Label is 1 if within prediction horizon of onset
                prediction_horizon = self.config['features']['prediction_horizon_hours']
                hours_to_onset = sepsis_onset_hour - hour
                if hours_to_onset <= prediction_horizon and hours_to_onset > 0:
                    record['sepsis_label'] = 1  # About to develop sepsis
                elif hours_to_onset <= 0:
                    record['sepsis_label'] = 1  # Already has sepsis
                else:
                    record['sepsis_label'] = 0
            else:
                record['sepsis_label'] = 0

            # Store hours until sepsis onset (for evaluation)
            if has_sepsis and sepsis_onset_hour is not None:
                record['hours_to_sepsis'] = max(0, sepsis_onset_hour - hour)
            else:
                record['hours_to_sepsis'] = -1  # -1 indicates no sepsis

            records.append(record)

        return pd.DataFrame(records)

    def _generate_labs(
        self,
        patient_id: int,
        stay_hours: int,
        has_sepsis: bool,
        sepsis_onset_hour: Optional[int]
    ) -> pd.DataFrame:
        """Generate laboratory values."""
        freq = self.data_config['labs_frequency_hours']
        n_measurements = stay_hours // freq

        records = []

        for i in range(n_measurements):
            hour = i * freq

            # Calculate sepsis progression factor
            if has_sepsis and sepsis_onset_hour is not None:
                hours_before_onset = sepsis_onset_hour - hour
                if hours_before_onset <= 0:
                    progression = 1.0
                elif hours_before_onset <= 12:
                    progression = 1.0 - (hours_before_onset / 12.0)
                else:
                    progression = 0.0
            else:
                progression = 0.0

            record = {
                'patient_id': patient_id,
                'hour': hour,
                'timestamp': pd.Timestamp('2024-01-01') + pd.Timedelta(hours=hour)
            }

            # Lactate
            lac_config = self.labs_config['lactate']
            lactate = lac_config['normal_mean'] + np.random.normal(0, lac_config['normal_std'])
            lactate += progression * lac_config['sepsis_increase']
            lactate += np.random.normal(0, 0.2)
            record['lactate'] = round(np.clip(lactate, 0.5, 15), 2)

            # WBC (can be high or low in sepsis)
            wbc_config = self.labs_config['wbc']
            wbc = wbc_config['normal_mean'] + np.random.normal(0, wbc_config['normal_std'])
            if has_sepsis and progression > 0:
                # 70% high WBC, 30% low WBC in sepsis
                if np.random.random() < 0.7:
                    wbc += progression * wbc_config['sepsis_change']
                else:
                    wbc -= progression * wbc_config['sepsis_change'] * 0.5
            wbc += np.random.normal(0, 0.5)
            record['wbc'] = round(np.clip(wbc, 1, 40), 1)

            # Creatinine
            cr_config = self.labs_config['creatinine']
            creatinine = cr_config['normal_mean'] + np.random.normal(0, cr_config['normal_std'])
            creatinine += progression * cr_config['sepsis_increase']
            creatinine += np.random.normal(0, 0.1)
            record['creatinine'] = round(np.clip(creatinine, 0.3, 10), 2)

            # Platelets
            plt_config = self.labs_config['platelets']
            platelets = plt_config['normal_mean'] + np.random.normal(0, plt_config['normal_std'])
            platelets -= progression * plt_config['sepsis_decrease']
            platelets += np.random.normal(0, 10)
            record['platelets'] = round(np.clip(platelets, 20, 500), 0)

            # Bilirubin
            bili_config = self.labs_config['bilirubin']
            bilirubin = bili_config['normal_mean'] + np.random.normal(0, bili_config['normal_std'])
            bilirubin += progression * bili_config['sepsis_increase']
            bilirubin += np.random.normal(0, 0.1)
            record['bilirubin'] = round(np.clip(bilirubin, 0.1, 20), 2)

            # Add some missing values (realistic)
            missing_prob = 0.05
            for col in ['lactate', 'wbc', 'creatinine', 'platelets', 'bilirubin']:
                if np.random.random() < missing_prob:
                    record[col] = np.nan

            records.append(record)

        return pd.DataFrame(records)

    def save_dataset(
        self,
        demographics_df: pd.DataFrame,
        vitals_df: pd.DataFrame,
        labs_df: pd.DataFrame,
        output_dir: Optional[str] = None
    ) -> None:
        """Save generated dataset to CSV files."""
        if output_dir is None:
            output_dir = self.data_config['output_dir']

        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        demographics_df.to_csv(output_path / 'demographics.csv', index=False)
        vitals_df.to_csv(output_path / 'vitals.csv', index=False)
        labs_df.to_csv(output_path / 'labs.csv', index=False)

        print(f"Dataset saved to {output_path}")
        print(f"  - demographics.csv: {len(demographics_df)} patients")
        print(f"  - vitals.csv: {len(vitals_df)} records")
        print(f"  - labs.csv: {len(labs_df)} records")


def main():
    """Generate and save synthetic dataset."""
    generator = SyntheticICUDataGenerator()
    demographics_df, vitals_df, labs_df = generator.generate_dataset()
    generator.save_dataset(demographics_df, vitals_df, labs_df)

    # Print summary statistics
    print("\nDataset Summary:")
    print(f"Total patients: {len(demographics_df)}")
    print(f"Sepsis cases: {demographics_df['has_sepsis'].sum()}")
    print(f"Non-sepsis cases: {(~demographics_df['has_sepsis']).sum()}")
    print(f"\nVitals records: {len(vitals_df)}")
    print(f"Labs records: {len(labs_df)}")

    # Sample of sepsis progression
    sepsis_patient = demographics_df[demographics_df['has_sepsis']].iloc[0]['patient_id']
    print(f"\nSample sepsis patient {sepsis_patient} vitals:")
    sample = vitals_df[vitals_df['patient_id'] == sepsis_patient][
        ['hour', 'heart_rate', 'temperature', 'map', 'sepsis_label']
    ].head(10)
    print(sample.to_string(index=False))


if __name__ == "__main__":
    main()
