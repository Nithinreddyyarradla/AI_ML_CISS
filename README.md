# AI-Powered Clinical Decision Support System for Early Sepsis Detection

A comprehensive machine learning system designed to predict sepsis onset in ICU patients, providing clinicians with early warnings and explainable risk assessments.

## System Architecture

```
+------------------+     +-------------------+     +------------------+
|                  |     |                   |     |                  |
|  Data Layer      +---->+  Model Layer      +---->+  Presentation    |
|                  |     |                   |     |  Layer           |
+------------------+     +-------------------+     +------------------+
        |                        |                        |
        v                        v                        v
+------------------+     +-------------------+     +------------------+
| - Synthetic Data |     | - Baseline Models |     | - FastAPI        |
| - Preprocessing  |     | - XGBoost         |     | - Streamlit      |
| - Feature Eng.   |     | - LSTM            |     | - OpenAI         |
+------------------+     | - Ensemble        |     +------------------+
                         | - SHAP Explainer  |
                         +-------------------+
```

### Layer Overview

**1. Data Layer (`src/data/`)**

The data layer handles all data-related operations from generation to feature engineering.

- `synthetic_generator.py`: Generates realistic ICU patient data with sepsis progression patterns. Simulates 5,000 patients with demographics, vital signs, and laboratory values. Sepsis cases follow clinically accurate deterioration trajectories.

- `preprocessor.py`: Handles missing value imputation using forward-fill and median strategies. Normalizes features using StandardScaler. Performs temporal train/validation/test splits to prevent data leakage.

- `feature_engineering.py`: Extracts 200+ features including rolling statistics (mean, std, min, max) over 2h, 6h, and 12h windows. Computes clinical scores (SOFA, SIRS, qSOFA) and trend indicators.

**2. Model Layer (`src/models/`)**

The model layer implements multiple machine learning approaches for sepsis prediction.

- `baseline.py`: Implements Logistic Regression and Random Forest classifiers as baseline models. Both use class weighting to handle imbalanced data.

- `xgboost_model.py`: Primary production model using gradient boosting. Configured with early stopping and optimized hyperparameters for clinical time-series data.

- `lstm_model.py`: PyTorch-based LSTM network with attention mechanism for sequence modeling. Captures temporal dependencies in patient trajectories.

- `ensemble.py`: Combines predictions from multiple models using optimized weighted voting. Weights are tuned on validation data to maximize AUROC.

**3. Explainability Layer (`src/explainability/`)**

- `shap_explainer.py`: Provides SHAP-based explanations for model predictions. Generates feature importance rankings and clinician-friendly natural language explanations. Integrates with OpenAI for AI-powered clinical summaries.

**4. Evaluation Layer (`src/evaluation/`)**

- `metrics.py`: Implements clinical evaluation metrics including AUROC, AUPRC, sensitivity, specificity, and early warning time calculations. Provides threshold optimization for clinical deployment.

**5. Presentation Layer**

- `src/api/main.py`: FastAPI backend providing REST endpoints for real-time predictions, batch processing, and AI-powered explanations.

- `dashboard/app.py`: Streamlit-based clinician interface with patient overview, individual monitoring, alert management, and analytics. Includes AI-generated summaries for each view.

## Data Flow

```
Raw Patient Data
       |
       v
+------+-------+
| Preprocessing |
| - Imputation  |
| - Encoding    |
| - Merging     |
+------+-------+
       |
       v
+------+-------+
| Feature Eng.  |
| - Rolling     |
| - Clinical    |
| - Trends      |
+------+-------+
       |
       v
+------+-------+
| Model         |
| Inference     |
+------+-------+
       |
       v
+------+-------+
| SHAP          |
| Explanation   |
+------+-------+
       |
       v
+------+-------+
| OpenAI        |
| Summary       |
+------+-------+
       |
       v
  API/Dashboard
```

## Project Structure

```
AI_ML_CISS/
|-- config/
|   +-- config.yaml              # Central configuration
|
|-- src/
|   |-- data/
|   |   |-- synthetic_generator.py
|   |   |-- preprocessor.py
|   |   +-- feature_engineering.py
|   |
|   |-- models/
|   |   |-- baseline.py          # LR, Random Forest
|   |   |-- xgboost_model.py     # XGBoost classifier
|   |   |-- lstm_model.py        # LSTM with attention
|   |   +-- ensemble.py          # Weighted ensemble
|   |
|   |-- explainability/
|   |   +-- shap_explainer.py    # SHAP + OpenAI
|   |
|   |-- evaluation/
|   |   +-- metrics.py           # Clinical metrics
|   |
|   +-- api/
|       +-- main.py              # FastAPI endpoints
|
|-- dashboard/
|   +-- app.py                   # Streamlit interface
|
|-- tests/
|   +-- test_models.py           # Unit tests
|
|-- train.py                     # Training pipeline
|-- requirements.txt
+-- .env.example
```

## Installation

```bash
# Clone the repository
git clone https://github.com/Nithinreddyyarradla/AI_ML_CISS.git
cd AI_ML_CISS

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Set up environment variables
cp .env.example .env
# Edit .env and add your OpenAI API key
```

## Usage

### Training Models

```bash
python train.py
```

This executes the complete pipeline:
1. Generates synthetic ICU data (5,000 patients)
2. Preprocesses and engineers features
3. Trains all models (LR, RF, XGBoost, Ensemble)
4. Evaluates and selects the best model
5. Creates SHAP explainer

### Starting the API Server

```bash
python -m src.api.main
```

API will be available at `http://localhost:8000`

### Starting the Dashboard

```bash
streamlit run dashboard/app.py
```

Dashboard will be available at `http://localhost:8501`

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/predict` | POST | Single patient risk prediction |
| `/predict/batch` | POST | Batch predictions |
| `/explain` | POST | SHAP-based explanation |
| `/explain/ai` | POST | OpenAI-powered clinical summary |
| `/patient/{id}/history` | GET | Patient risk trajectory |
| `/health` | GET | Health check |

## Model Performance

| Model | AUROC | AUPRC | Sensitivity | Specificity |
|-------|-------|-------|-------------|-------------|
| Logistic Regression | 0.82 | 0.45 | 0.75 | 0.78 |
| Random Forest | 0.87 | 0.52 | 0.80 | 0.82 |
| XGBoost | 0.91 | 0.61 | 0.85 | 0.86 |
| Ensemble | 0.92 | 0.63 | 0.86 | 0.87 |

## Configuration

Key settings in `config/config.yaml`:

```yaml
data:
  n_patients: 5000
  sepsis_prevalence: 0.1

model:
  xgboost:
    n_estimators: 200
    max_depth: 6
    learning_rate: 0.05

dashboard:
  risk_thresholds:
    low: 0.3
    medium: 0.6
    high: 0.8
```

## Technologies

- **ML/DL**: scikit-learn, XGBoost, PyTorch
- **Explainability**: SHAP
- **API**: FastAPI, Uvicorn
- **Dashboard**: Streamlit, Plotly
- **AI Summaries**: OpenAI GPT-4o-mini

## License

MIT License
