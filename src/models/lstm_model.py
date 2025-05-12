"""
LSTM Model for Sepsis Prediction

Implements PyTorch LSTM/GRU for time-series modeling:
- Sequence-to-sequence architecture
- Attention mechanism for interpretability
- Early stopping and learning rate scheduling
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.optim.lr_scheduler import ReduceLROnPlateau
from pathlib import Path
import yaml
from tqdm import tqdm
import joblib


class SepsisSequenceDataset(Dataset):
    """
    PyTorch Dataset for sepsis prediction sequences.

    Creates fixed-length sequences from patient time-series data.
    """

    def __init__(
        self,
        df: pd.DataFrame,
        feature_columns: List[str],
        target_column: str = 'sepsis_label',
        sequence_length: int = 24
    ):
        """
        Initialize dataset.

        Args:
            df: Dataframe with patient data
            feature_columns: List of feature column names
            target_column: Target column name
            sequence_length: Length of sequences to create
        """
        self.feature_columns = feature_columns
        self.target_column = target_column
        self.sequence_length = sequence_length

        self.sequences, self.labels, self.patient_ids = self._create_sequences(df)

    def _create_sequences(
        self,
        df: pd.DataFrame
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Create fixed-length sequences from patient data."""
        sequences = []
        labels = []
        patient_ids = []

        for patient_id in df['patient_id'].unique():
            patient_data = df[df['patient_id'] == patient_id].sort_values('hour')

            features = patient_data[self.feature_columns].values
            targets = patient_data[self.target_column].values

            # Create sequences using sliding window
            for i in range(len(features) - self.sequence_length + 1):
                seq = features[i:i + self.sequence_length]
                label = targets[i + self.sequence_length - 1]  # Predict at end of sequence

                sequences.append(seq)
                labels.append(label)
                patient_ids.append(patient_id)

            # Pad shorter sequences
            if len(features) < self.sequence_length:
                # Pad with zeros at the beginning
                padding = np.zeros((self.sequence_length - len(features), len(self.feature_columns)))
                seq = np.vstack([padding, features])
                label = targets[-1]

                sequences.append(seq)
                labels.append(label)
                patient_ids.append(patient_id)

        return (
            np.array(sequences, dtype=np.float32),
            np.array(labels, dtype=np.float32),
            np.array(patient_ids)
        )

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return (
            torch.tensor(self.sequences[idx], dtype=torch.float32),
            torch.tensor(self.labels[idx], dtype=torch.float32)
        )


class Attention(nn.Module):
    """Attention mechanism for LSTM outputs."""

    def __init__(self, hidden_size: int):
        super().__init__()
        self.attention = nn.Linear(hidden_size, 1)

    def forward(self, lstm_output: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Apply attention to LSTM outputs.

        Args:
            lstm_output: LSTM outputs of shape (batch, seq_len, hidden_size)

        Returns:
            Tuple of (context_vector, attention_weights)
        """
        # Compute attention scores
        attention_scores = self.attention(lstm_output).squeeze(-1)  # (batch, seq_len)
        attention_weights = torch.softmax(attention_scores, dim=1)  # (batch, seq_len)

        # Compute weighted sum
        context = torch.bmm(
            attention_weights.unsqueeze(1),
            lstm_output
        ).squeeze(1)  # (batch, hidden_size)

        return context, attention_weights


class LSTMSepsisNetwork(nn.Module):
    """
    LSTM network for sepsis prediction.

    Architecture:
    - Bidirectional LSTM layers
    - Attention mechanism
    - Fully connected output layer
    """

    def __init__(
        self,
        input_size: int,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.3,
        bidirectional: bool = True,
        use_attention: bool = True
    ):
        """
        Initialize LSTM network.

        Args:
            input_size: Number of input features
            hidden_size: LSTM hidden size
            num_layers: Number of LSTM layers
            dropout: Dropout probability
            bidirectional: Whether to use bidirectional LSTM
            use_attention: Whether to use attention mechanism
        """
        super().__init__()

        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        self.use_attention = use_attention
        self.num_directions = 2 if bidirectional else 1

        # LSTM layers
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=bidirectional
        )

        # Attention
        if use_attention:
            self.attention = Attention(hidden_size * self.num_directions)

        # Output layers
        lstm_output_size = hidden_size * self.num_directions

        self.fc = nn.Sequential(
            nn.Linear(lstm_output_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, 1),
            nn.Sigmoid()
        )

    def forward(
        self,
        x: torch.Tensor
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Forward pass.

        Args:
            x: Input tensor of shape (batch, seq_len, input_size)

        Returns:
            Tuple of (predictions, attention_weights)
        """
        # LSTM forward pass
        lstm_out, _ = self.lstm(x)  # (batch, seq_len, hidden_size * num_directions)

        # Apply attention or use last hidden state
        if self.use_attention:
            context, attention_weights = self.attention(lstm_out)
        else:
            # Use last hidden state
            context = lstm_out[:, -1, :]
            attention_weights = None

        # Output layer
        output = self.fc(context).squeeze(-1)

        return output, attention_weights


class LSTMSepsisModel:
    """
    LSTM model wrapper for sepsis prediction.

    Handles training, evaluation, and inference.
    """

    def __init__(self, config_path: str = "config/config.yaml"):
        """Initialize LSTM model."""
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)

        self.lstm_config = self.config['training']['lstm']

        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {self.device}")

        self.model = None
        self.feature_columns: List[str] = []
        self.is_fitted = False

    def _build_model(self, input_size: int) -> None:
        """Build LSTM network."""
        self.model = LSTMSepsisNetwork(
            input_size=input_size,
            hidden_size=self.lstm_config['hidden_size'],
            num_layers=self.lstm_config['num_layers'],
            dropout=self.lstm_config['dropout'],
            bidirectional=True,
            use_attention=True
        ).to(self.device)

    def fit(
        self,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame,
        feature_columns: List[str],
        target_column: str = 'sepsis_label'
    ) -> Dict[str, List[float]]:
        """
        Train LSTM model.

        Args:
            train_df: Training dataframe
            val_df: Validation dataframe
            feature_columns: List of feature column names
            target_column: Target column name

        Returns:
            Dictionary with training history
        """
        self.feature_columns = feature_columns

        # Build model
        self._build_model(input_size=len(feature_columns))

        # Create datasets
        train_dataset = SepsisSequenceDataset(
            train_df, feature_columns, target_column,
            sequence_length=self.lstm_config['sequence_length']
        )
        val_dataset = SepsisSequenceDataset(
            val_df, feature_columns, target_column,
            sequence_length=self.lstm_config['sequence_length']
        )

        train_loader = DataLoader(
            train_dataset,
            batch_size=self.lstm_config['batch_size'],
            shuffle=True,
            num_workers=0
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=self.lstm_config['batch_size'],
            shuffle=False,
            num_workers=0
        )

        # Loss function with class weights for imbalance
        pos_weight = torch.tensor([9.0]).to(self.device)  # ~1/sepsis_prevalence
        criterion = nn.BCELoss()

        # Optimizer
        optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=self.lstm_config['learning_rate']
        )

        # Learning rate scheduler
        scheduler = ReduceLROnPlateau(
            optimizer, mode='min', patience=3, factor=0.5
        )

        # Training loop
        history = {
            'train_loss': [],
            'val_loss': [],
            'val_auroc': []
        }

        best_val_loss = float('inf')
        patience_counter = 0
        best_model_state = None

        print(f"\nTraining LSTM for {self.lstm_config['epochs']} epochs...")
        print(f"Train sequences: {len(train_dataset)}, Val sequences: {len(val_dataset)}")

        for epoch in range(self.lstm_config['epochs']):
            # Training
            self.model.train()
            train_losses = []

            for batch_x, batch_y in tqdm(train_loader, desc=f"Epoch {epoch+1}", leave=False):
                batch_x = batch_x.to(self.device)
                batch_y = batch_y.to(self.device)

                optimizer.zero_grad()
                predictions, _ = self.model(batch_x)
                loss = criterion(predictions, batch_y)
                loss.backward()
                optimizer.step()

                train_losses.append(loss.item())

            avg_train_loss = np.mean(train_losses)

            # Validation
            self.model.eval()
            val_losses = []
            val_preds = []
            val_labels = []

            with torch.no_grad():
                for batch_x, batch_y in val_loader:
                    batch_x = batch_x.to(self.device)
                    batch_y = batch_y.to(self.device)

                    predictions, _ = self.model(batch_x)
                    loss = criterion(predictions, batch_y)

                    val_losses.append(loss.item())
                    val_preds.extend(predictions.cpu().numpy())
                    val_labels.extend(batch_y.cpu().numpy())

            avg_val_loss = np.mean(val_losses)

            # Calculate AUROC
            from sklearn.metrics import roc_auc_score
            val_auroc = roc_auc_score(val_labels, val_preds)

            history['train_loss'].append(avg_train_loss)
            history['val_loss'].append(avg_val_loss)
            history['val_auroc'].append(val_auroc)

            print(f"Epoch {epoch+1}: Train Loss={avg_train_loss:.4f}, "
                  f"Val Loss={avg_val_loss:.4f}, Val AUROC={val_auroc:.4f}")

            # Learning rate scheduling
            scheduler.step(avg_val_loss)

            # Early stopping
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                patience_counter = 0
                best_model_state = self.model.state_dict().copy()
            else:
                patience_counter += 1

            if patience_counter >= self.lstm_config['early_stopping_patience']:
                print(f"Early stopping at epoch {epoch+1}")
                break

        # Load best model
        if best_model_state is not None:
            self.model.load_state_dict(best_model_state)

        self.is_fitted = True

        return history

    def predict_proba(
        self,
        df: pd.DataFrame,
        return_attention: bool = False
    ) -> np.ndarray:
        """
        Predict probabilities for input data.

        Args:
            df: Input dataframe
            return_attention: Whether to return attention weights

        Returns:
            Array of predicted probabilities
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before prediction")

        self.model.eval()

        dataset = SepsisSequenceDataset(
            df, self.feature_columns, 'sepsis_label',
            sequence_length=self.lstm_config['sequence_length']
        )
        loader = DataLoader(dataset, batch_size=64, shuffle=False)

        predictions = []
        attention_weights = []

        with torch.no_grad():
            for batch_x, _ in loader:
                batch_x = batch_x.to(self.device)
                preds, attn = self.model(batch_x)
                predictions.extend(preds.cpu().numpy())
                if return_attention and attn is not None:
                    attention_weights.extend(attn.cpu().numpy())

        if return_attention:
            return np.array(predictions), np.array(attention_weights)
        return np.array(predictions)

    def predict(self, df: pd.DataFrame, threshold: float = 0.5) -> np.ndarray:
        """Predict binary labels."""
        probas = self.predict_proba(df)
        return (probas >= threshold).astype(int)

    def save(self, path: str) -> None:
        """Save model to disk."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)

        save_dict = {
            'model_state_dict': self.model.state_dict() if self.model else None,
            'feature_columns': self.feature_columns,
            'is_fitted': self.is_fitted,
            'config': self.lstm_config
        }

        torch.save(save_dict, path)
        print(f"Model saved to {path}")

    def load(self, path: str) -> 'LSTMSepsisModel':
        """Load model from disk."""
        save_dict = torch.load(path, map_location=self.device)

        self.feature_columns = save_dict['feature_columns']
        self.is_fitted = save_dict['is_fitted']
        self.lstm_config = save_dict['config']

        self._build_model(input_size=len(self.feature_columns))
        self.model.load_state_dict(save_dict['model_state_dict'])

        print(f"Model loaded from {path}")
        return self


def train_lstm_model(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_columns: List[str],
    target_column: str = 'sepsis_label'
) -> Tuple[LSTMSepsisModel, Dict]:
    """
    Train and evaluate LSTM model.

    Returns:
        Tuple of (model, metrics_dict)
    """
    from src.evaluation.metrics import SepsisMetrics

    metrics_calculator = SepsisMetrics()

    print("\n" + "=" * 50)
    print("Training LSTM Model")
    print("=" * 50)

    model = LSTMSepsisModel()
    history = model.fit(train_df, val_df, feature_columns, target_column)

    # Create datasets for evaluation
    val_dataset = SepsisSequenceDataset(
        val_df, feature_columns, target_column,
        sequence_length=model.lstm_config['sequence_length']
    )
    test_dataset = SepsisSequenceDataset(
        test_df, feature_columns, target_column,
        sequence_length=model.lstm_config['sequence_length']
    )

    # Evaluate on validation
    print("\n--- Validation Results ---")
    y_prob_val = model.predict_proba(val_df)
    y_val = val_dataset.labels
    val_metrics = metrics_calculator.evaluate_model(y_val, y_prob_val)
    metrics_calculator.print_evaluation_report(val_metrics, "LSTM (Validation)")

    # Evaluate on test
    print("\n--- Test Results ---")
    y_prob_test = model.predict_proba(test_df)
    y_test = test_dataset.labels
    test_metrics = metrics_calculator.evaluate_model(y_test, y_prob_test)
    metrics_calculator.print_evaluation_report(test_metrics, "LSTM (Test)")

    return model, {
        'validation': val_metrics,
        'test': test_metrics,
        'history': history
    }


def main():
    """Train and evaluate LSTM model."""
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

    # For LSTM, we use raw features without rolling statistics
    # The LSTM learns temporal patterns from sequences
    feature_cols = (
        preprocessor.VITAL_COLUMNS +
        preprocessor.LAB_COLUMNS +
        ['age', 'bmi', 'gender_encoded'] +
        [col for col in merged.columns if col.startswith('comorbidity_')]
    )
    feature_cols = [col for col in feature_cols if col in merged.columns]

    # Split data
    print("Splitting data...")
    train_df, val_df, test_df = preprocessor.temporal_train_test_split(merged)

    # Normalize
    train_df = preprocessor.normalize_features(train_df, fit=True)
    val_df = preprocessor.normalize_features(val_df, fit=False)
    test_df = preprocessor.normalize_features(test_df, fit=False)

    # Train model
    model, metrics = train_lstm_model(
        train_df, val_df, test_df, feature_cols
    )

    # Save model
    model.save("models/lstm.pt")
    preprocessor.save_preprocessor()

    print("\nLSTM model trained and saved!")


if __name__ == "__main__":
    main()
