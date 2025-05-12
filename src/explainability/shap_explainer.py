"""
SHAP-based Model Explainability for Sepsis Prediction

Provides:
- SHAP values for tree-based models (TreeExplainer)
- SHAP values for any model (KernelExplainer)
- Clinician-friendly explanations
- OpenAI-powered natural language summaries
- Visualization utilities
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Any
import shap
from pathlib import Path
import yaml
import joblib
import os

try:
    from openai import OpenAI
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False


class SepsisExplainer:
    """
    SHAP-based explainability for sepsis prediction models.

    Generates interpretable explanations for model predictions,
    suitable for clinical decision support.
    """

    # Clinician-friendly feature names
    FEATURE_DISPLAY_NAMES = {
        'heart_rate': 'Heart Rate',
        'systolic_bp': 'Systolic Blood Pressure',
        'diastolic_bp': 'Diastolic Blood Pressure',
        'map': 'Mean Arterial Pressure',
        'temperature': 'Temperature',
        'respiratory_rate': 'Respiratory Rate',
        'spo2': 'Oxygen Saturation',
        'lactate': 'Lactate Level',
        'wbc': 'White Blood Cell Count',
        'creatinine': 'Creatinine',
        'platelets': 'Platelet Count',
        'bilirubin': 'Bilirubin',
        'age': 'Age',
        'bmi': 'BMI',
        'sofa_score': 'SOFA Score',
        'sirs_score': 'SIRS Score',
        'qsofa_score': 'qSOFA Score',
        'shock_index': 'Shock Index'
    }

    # Clinical interpretation thresholds
    CLINICAL_THRESHOLDS = {
        'heart_rate': {'high': 100, 'low': 60, 'unit': 'bpm'},
        'temperature': {'high': 38.0, 'low': 36.0, 'unit': '°C'},
        'respiratory_rate': {'high': 22, 'low': 12, 'unit': '/min'},
        'systolic_bp': {'high': 140, 'low': 90, 'unit': 'mmHg'},
        'map': {'high': 100, 'low': 65, 'unit': 'mmHg'},
        'spo2': {'low': 94, 'unit': '%'},
        'lactate': {'high': 2.0, 'unit': 'mmol/L'},
        'wbc': {'high': 12.0, 'low': 4.0, 'unit': '×10⁹/L'},
        'creatinine': {'high': 1.5, 'unit': 'mg/dL'},
        'platelets': {'low': 150, 'unit': '×10⁹/L'}
    }

    def __init__(self, config_path: str = "config/config.yaml", openai_api_key: str = None):
        """Initialize explainer."""
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)

        self.explainer = None
        self.feature_columns: List[str] = []
        self.background_data = None

        # Initialize OpenAI client
        self.openai_client = None
        if OPENAI_AVAILABLE:
            api_key = openai_api_key or os.environ.get("OPENAI_API_KEY")
            if api_key:
                self.openai_client = OpenAI(api_key=api_key)
                print("OpenAI client initialized for natural language summaries")

    def fit(
        self,
        model: Any,
        X_background: pd.DataFrame,
        feature_columns: List[str],
        model_type: str = 'tree'
    ) -> 'SepsisExplainer':
        """
        Fit the SHAP explainer.

        Args:
            model: Trained model (sklearn-compatible or XGBoost)
            X_background: Background data for SHAP (typically training data sample)
            feature_columns: Feature column names
            model_type: Type of explainer ('tree', 'kernel', 'deep')
        """
        self.feature_columns = feature_columns
        self.background_data = X_background[feature_columns].values

        # Sample background if too large
        max_background = 100
        if len(self.background_data) > max_background:
            idx = np.random.choice(
                len(self.background_data),
                max_background,
                replace=False
            )
            self.background_data = self.background_data[idx]

        # Create appropriate explainer
        if model_type == 'tree':
            # For tree-based models (RF, XGBoost)
            try:
                self.explainer = shap.TreeExplainer(model)
                print("Using TreeExplainer")
            except Exception as e:
                print(f"TreeExplainer failed: {e}")
                print("Falling back to KernelExplainer")
                model_type = 'kernel'

        if model_type == 'kernel':
            # For any model (slower but universal)
            def predict_fn(X):
                return model.predict_proba(X)[:, 1]

            self.explainer = shap.KernelExplainer(
                predict_fn,
                self.background_data
            )
            print("Using KernelExplainer")

        return self

    def explain_prediction(
        self,
        X: pd.DataFrame,
        index: int = 0
    ) -> Dict[str, Any]:
        """
        Generate SHAP explanation for a single prediction.

        Args:
            X: Input dataframe
            index: Row index to explain

        Returns:
            Dictionary with SHAP values and interpretation
        """
        X_explain = X[self.feature_columns].values[index:index+1]

        # Compute SHAP values
        shap_values = self.explainer.shap_values(X_explain)

        # Handle different SHAP output formats
        if isinstance(shap_values, list):
            shap_values = shap_values[1]  # For binary classification

        shap_values = shap_values.flatten()

        # Get base value (expected value)
        if hasattr(self.explainer, 'expected_value'):
            if isinstance(self.explainer.expected_value, np.ndarray):
                base_value = self.explainer.expected_value[1]
            else:
                base_value = self.explainer.expected_value
        else:
            base_value = 0.5

        # Create feature importance ranking
        feature_importance = pd.DataFrame({
            'feature': self.feature_columns,
            'value': X_explain.flatten(),
            'shap_value': shap_values,
            'abs_shap': np.abs(shap_values)
        }).sort_values('abs_shap', ascending=False)

        return {
            'shap_values': shap_values,
            'base_value': base_value,
            'feature_importance': feature_importance,
            'input_values': X_explain.flatten()
        }

    def explain_batch(
        self,
        X: pd.DataFrame,
        max_samples: int = 100
    ) -> shap.Explanation:
        """
        Generate SHAP explanations for multiple samples.

        Args:
            X: Input dataframe
            max_samples: Maximum samples to explain

        Returns:
            SHAP Explanation object
        """
        X_explain = X[self.feature_columns].values

        if len(X_explain) > max_samples:
            idx = np.random.choice(len(X_explain), max_samples, replace=False)
            X_explain = X_explain[idx]

        shap_values = self.explainer.shap_values(X_explain)

        if isinstance(shap_values, list):
            shap_values = shap_values[1]

        return shap.Explanation(
            values=shap_values,
            base_values=self.explainer.expected_value if hasattr(self.explainer, 'expected_value') else 0.5,
            data=X_explain,
            feature_names=self.feature_columns
        )

    def get_top_features(
        self,
        explanation: Dict[str, Any],
        top_n: int = 5,
        direction: str = 'both'
    ) -> pd.DataFrame:
        """
        Get top contributing features.

        Args:
            explanation: Output from explain_prediction
            top_n: Number of top features
            direction: 'positive' (increase risk), 'negative' (decrease risk), or 'both'
        """
        df = explanation['feature_importance'].copy()

        if direction == 'positive':
            df = df[df['shap_value'] > 0].head(top_n)
        elif direction == 'negative':
            df = df[df['shap_value'] < 0].head(top_n)
        else:
            df = df.head(top_n)

        return df

    def generate_clinical_explanation(
        self,
        explanation: Dict[str, Any],
        risk_score: float,
        top_n: int = 5
    ) -> str:
        """
        Generate a clinician-friendly text explanation.

        Args:
            explanation: Output from explain_prediction
            risk_score: Model's predicted risk probability
            top_n: Number of factors to include

        Returns:
            Natural language explanation string
        """
        # Risk level
        if risk_score >= 0.8:
            risk_level = "HIGH"
            risk_desc = "significantly elevated"
        elif risk_score >= 0.6:
            risk_level = "MODERATE-HIGH"
            risk_desc = "moderately elevated"
        elif risk_score >= 0.4:
            risk_level = "MODERATE"
            risk_desc = "moderate"
        else:
            risk_level = "LOW"
            risk_desc = "relatively low"

        explanation_text = f"SEPSIS RISK ASSESSMENT\n"
        explanation_text += f"{'=' * 40}\n\n"
        explanation_text += f"Risk Score: {risk_score:.1%} ({risk_level})\n\n"
        explanation_text += f"The patient's sepsis risk is {risk_desc}.\n\n"

        # Get top risk factors
        top_positive = self.get_top_features(explanation, top_n, 'positive')
        top_negative = self.get_top_features(explanation, top_n, 'negative')

        if len(top_positive) > 0:
            explanation_text += "FACTORS INCREASING RISK:\n"
            explanation_text += "-" * 30 + "\n"

            for _, row in top_positive.iterrows():
                feature = row['feature']
                value = row['value']
                shap_val = row['shap_value']

                display_name = self._get_display_name(feature)
                clinical_note = self._get_clinical_note(feature, value)

                explanation_text += f"• {display_name}"
                if clinical_note:
                    explanation_text += f" - {clinical_note}"
                explanation_text += f" (impact: +{shap_val:.3f})\n"

        if len(top_negative) > 0:
            explanation_text += "\nFACTORS DECREASING RISK:\n"
            explanation_text += "-" * 30 + "\n"

            for _, row in top_negative.iterrows():
                feature = row['feature']
                value = row['value']
                shap_val = row['shap_value']

                display_name = self._get_display_name(feature)
                clinical_note = self._get_clinical_note(feature, value)

                explanation_text += f"• {display_name}"
                if clinical_note:
                    explanation_text += f" - {clinical_note}"
                explanation_text += f" (impact: {shap_val:.3f})\n"

        explanation_text += "\n" + "=" * 40 + "\n"
        explanation_text += "Note: This is a decision support tool. "
        explanation_text += "Clinical judgment should always be applied."

        return explanation_text

    def generate_openai_explanation(
        self,
        explanation: Dict[str, Any],
        risk_score: float,
        patient_data: Optional[Dict[str, Any]] = None,
        top_n: int = 5,
        model: str = "gpt-4o-mini"
    ) -> str:
        """
        Generate a clinician-friendly natural language explanation using OpenAI.

        Args:
            explanation: Output from explain_prediction
            risk_score: Model's predicted risk probability
            patient_data: Optional additional patient context (age, etc.)
            top_n: Number of top factors to include
            model: OpenAI model to use (default: gpt-4o-mini)

        Returns:
            Natural language clinical summary from OpenAI
        """
        if not self.openai_client:
            print("OpenAI client not available. Falling back to template explanation.")
            return self.generate_clinical_explanation(explanation, risk_score, top_n)

        # Get top risk factors
        top_positive = self.get_top_features(explanation, top_n, 'positive')
        top_negative = self.get_top_features(explanation, top_n, 'negative')

        # Build context for OpenAI
        risk_factors_increasing = []
        for _, row in top_positive.iterrows():
            display_name = self._get_display_name(row['feature'])
            risk_factors_increasing.append({
                'feature': display_name,
                'value': float(row['value']),
                'impact': float(row['shap_value'])
            })

        risk_factors_decreasing = []
        for _, row in top_negative.iterrows():
            display_name = self._get_display_name(row['feature'])
            risk_factors_decreasing.append({
                'feature': display_name,
                'value': float(row['value']),
                'impact': float(row['shap_value'])
            })

        # Determine risk level
        if risk_score >= 0.8:
            risk_level = "HIGH"
        elif risk_score >= 0.6:
            risk_level = "MODERATE-HIGH"
        elif risk_score >= 0.4:
            risk_level = "MODERATE"
        else:
            risk_level = "LOW"

        # Build the prompt
        prompt = f"""You are a clinical decision support assistant helping physicians understand sepsis risk predictions.
Generate a clear, professional clinical summary for the following patient's sepsis risk assessment.

PATIENT SEPSIS RISK ASSESSMENT:
- Risk Score: {risk_score:.1%} ({risk_level} risk)
- Factors INCREASING sepsis risk: {risk_factors_increasing}
- Factors DECREASING sepsis risk: {risk_factors_decreasing}
"""
        if patient_data:
            prompt += f"\nAdditional Patient Context: {patient_data}\n"

        prompt += """
Please provide:
1. A brief summary of the overall risk level (1-2 sentences)
2. Key clinical findings driving the risk (bullet points)
3. Protective factors present (bullet points)
4. Suggested monitoring or intervention considerations (brief)

Keep the response concise, clinically relevant, and actionable. Use medical terminology appropriately.
Do NOT include any disclaimers about being an AI - this is for clinical decision support.
End with a brief note that clinical judgment should be applied."""

        try:
            response = self.openai_client.chat.completions.create(
                model=model,
                messages=[
                    {
                        "role": "system",
                        "content": "You are an expert clinical decision support system specializing in sepsis early detection. Provide clear, actionable insights for ICU clinicians."
                    },
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                temperature=0.3,
                max_tokens=600
            )

            summary = response.choices[0].message.content

            # Add header and format
            formatted_summary = f"SEPSIS RISK ASSESSMENT - AI CLINICAL SUMMARY\n"
            formatted_summary += f"{'=' * 50}\n"
            formatted_summary += f"Risk Score: {risk_score:.1%} ({risk_level})\n"
            formatted_summary += f"{'=' * 50}\n\n"
            formatted_summary += summary

            return formatted_summary

        except Exception as e:
            print(f"OpenAI API error: {e}. Falling back to template explanation.")
            return self.generate_clinical_explanation(explanation, risk_score, top_n)

    def _get_display_name(self, feature: str) -> str:
        """Get human-readable feature name."""
        # Check direct mapping
        if feature in self.FEATURE_DISPLAY_NAMES:
            return self.FEATURE_DISPLAY_NAMES[feature]

        # Handle derived features
        for base_name, display_name in self.FEATURE_DISPLAY_NAMES.items():
            if feature.startswith(base_name):
                suffix = feature.replace(base_name, '').strip('_')

                if 'mean' in suffix:
                    window = suffix.split('_')[1].replace('h', '')
                    return f"{display_name} ({window}h average)"
                elif 'std' in suffix:
                    window = suffix.split('_')[1].replace('h', '')
                    return f"{display_name} ({window}h variability)"
                elif 'slope' in suffix:
                    return f"{display_name} (trend)"
                elif 'delta' in suffix:
                    return f"{display_name} (change)"

        # Return original if no mapping found
        return feature.replace('_', ' ').title()

    def _get_clinical_note(self, feature: str, value: float) -> str:
        """Generate clinical interpretation note for a feature value."""
        # Get base feature name
        base_feature = feature.split('_')[0]
        if base_feature not in self.CLINICAL_THRESHOLDS:
            return ""

        thresholds = self.CLINICAL_THRESHOLDS[base_feature]
        unit = thresholds.get('unit', '')

        # Note: values may be normalized, so this is simplified
        if 'high' in thresholds and value > 0.5:  # Assuming normalized
            return f"elevated"
        elif 'low' in thresholds and value < -0.5:  # Assuming normalized
            return f"low"

        return ""

    def get_global_importance(
        self,
        X: pd.DataFrame,
        max_samples: int = 500
    ) -> pd.DataFrame:
        """
        Compute global feature importance using SHAP.

        Args:
            X: Dataset for computing importance
            max_samples: Maximum samples to use

        Returns:
            DataFrame with global feature importance
        """
        explanation = self.explain_batch(X, max_samples)

        # Mean absolute SHAP value per feature
        mean_abs_shap = np.abs(explanation.values).mean(axis=0)

        importance_df = pd.DataFrame({
            'feature': self.feature_columns,
            'importance': mean_abs_shap,
            'display_name': [self._get_display_name(f) for f in self.feature_columns]
        }).sort_values('importance', ascending=False)

        return importance_df

    def plot_waterfall(
        self,
        explanation: Dict[str, Any],
        max_display: int = 10
    ):
        """
        Create waterfall plot for a single prediction.

        Requires matplotlib.
        """
        shap_values = explanation['shap_values']
        base_value = explanation['base_value']
        input_values = explanation['input_values']

        exp = shap.Explanation(
            values=shap_values,
            base_values=base_value,
            data=input_values,
            feature_names=self.feature_columns
        )

        return shap.plots.waterfall(exp, max_display=max_display, show=False)

    def plot_summary(
        self,
        X: pd.DataFrame,
        max_samples: int = 500
    ):
        """
        Create summary plot showing feature importance across all predictions.
        """
        explanation = self.explain_batch(X, max_samples)
        return shap.summary_plot(
            explanation.values,
            X[self.feature_columns].values[:len(explanation.values)],
            feature_names=self.feature_columns,
            show=False
        )

    def save(self, path: str) -> None:
        """Save explainer to disk."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)

        save_dict = {
            'feature_columns': self.feature_columns,
            'background_data': self.background_data
        }

        joblib.dump(save_dict, path)
        print(f"Explainer metadata saved to {path}")

    def load(self, path: str, model: Any, model_type: str = 'tree') -> 'SepsisExplainer':
        """Load explainer from disk."""
        save_dict = joblib.load(path)

        self.feature_columns = save_dict['feature_columns']
        self.background_data = save_dict['background_data']

        # Recreate explainer with model
        if model_type == 'tree':
            self.explainer = shap.TreeExplainer(model)
        else:
            def predict_fn(X):
                return model.predict_proba(X)[:, 1]
            self.explainer = shap.KernelExplainer(predict_fn, self.background_data)

        print(f"Explainer loaded from {path}")
        return self


def main():
    """Demonstrate explainability features."""
    import sys
    sys.path.insert(0, str(Path(__file__).parent.parent.parent))

    from src.data.preprocessor import DataPreprocessor
    from src.data.feature_engineering import FeatureEngineer
    from src.models.xgboost_model import XGBoostSepsisModel

    # Load data
    print("Loading data...")
    preprocessor = DataPreprocessor()
    demographics, vitals, labs = preprocessor.load_data()
    merged = preprocessor.merge_data(demographics, vitals, labs)
    merged = preprocessor.impute_missing_values(merged)
    merged = preprocessor.encode_categorical(merged)

    # Engineer features
    engineer = FeatureEngineer()
    engineered, new_features = engineer.engineer_features(merged)

    feature_cols = (
        preprocessor.VITAL_COLUMNS +
        preprocessor.LAB_COLUMNS +
        ['age', 'bmi', 'gender_encoded'] +
        [col for col in engineered.columns if col.startswith('comorbidity_')] +
        new_features
    )
    feature_cols = [col for col in feature_cols if col in engineered.columns]

    # Split and normalize
    train_df, val_df, test_df = preprocessor.temporal_train_test_split(engineered)
    train_df = preprocessor.normalize_features(train_df, fit=True)
    val_df = preprocessor.normalize_features(val_df, fit=False)
    test_df = preprocessor.normalize_features(test_df, fit=False)

    # Train model
    print("\nTraining XGBoost model...")
    y_train = train_df['sepsis_label'].values
    y_val = val_df['sepsis_label'].values

    model = XGBoostSepsisModel()
    model.fit(train_df, y_train, feature_cols, eval_set=(val_df, y_val))

    # Create explainer
    print("\nFitting SHAP explainer...")
    explainer = SepsisExplainer()
    explainer.fit(model.model, train_df, feature_cols, model_type='tree')

    # Explain a high-risk prediction
    print("\nFinding high-risk patient...")
    y_prob = model.predict_proba(test_df)
    high_risk_idx = np.where(y_prob > 0.7)[0]

    if len(high_risk_idx) > 0:
        idx = high_risk_idx[0]
        explanation = explainer.explain_prediction(test_df, idx)

        clinical_text = explainer.generate_clinical_explanation(
            explanation,
            y_prob[idx]
        )
        print(clinical_text)

    # Global importance
    print("\n\nGlobal Feature Importance (Top 15):")
    global_importance = explainer.get_global_importance(test_df)
    print(global_importance.head(15).to_string(index=False))

    # Save explainer
    explainer.save("models/explainer_metadata.joblib")

    print("\nExplainability demonstration complete!")


if __name__ == "__main__":
    main()
