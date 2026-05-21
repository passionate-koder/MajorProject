import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset
from sklearn.preprocessing import StandardScaler

class HospitalClientDataset(Dataset):
    """
    A PyTorch Dataset wrapper for a single hospital's clinical CSV data.
    Handles clinical feature preprocessing, categorical encoding, and local normalization.
    """

    def __init__(
        self, 
        csv_path: str, 
        target_column: str = "mortality", 
        scaler: StandardScaler = None,
        fit_scaler: bool = True
    ):
        """
        Args:
            csv_path: Path to the client's CSV dataset file.
            target_column: 'mortality' or 'readmission' (clinical target).
            scaler: An existing scikit-learn StandardScaler. If None, computes locally.
            fit_scaler: If True and scaler is None, fits a StandardScaler on local data.
        """
        self.csv_path = csv_path
        self.target_column = target_column
        
        # Load data
        self.df = pd.read_csv(csv_path)
        
        if len(self.df) == 0:
            raise ValueError(f"Dataset at {csv_path} is empty.")
            
        # Define continuous and categorical features
        self.continuous_cols = [
            "age", "heart_rate", "systolic_bp", "diastolic_bp", 
            "respiratory_rate", "temperature", "oxygen_saturation",
            "glucose", "creatinine", "wbc_count", "troponin"
        ]
        self.categorical_cols = ["gender", "admission_type"]
        
        # Extract features and targets
        self.X_raw = self.df[self.continuous_cols + self.categorical_cols].copy()
        self.y = self.df[self.target_column].values.astype(np.int64)
        
        # One-hot encode categorical features (fixed category values to prevent shape mismatch)
        self.X_encoded = self._encode_categorical(self.X_raw)
        
        # Normalization
        self.feature_cols = self.continuous_cols + [c for c in self.X_encoded.columns if c not in self.continuous_cols]
        
        X_numeric = self.X_encoded[self.feature_cols].values.astype(np.float32)
        
        # Fit or apply scaling
        if scaler is not None:
            self.scaler = scaler
            self.X_scaled = self.scaler.transform(X_numeric)
        elif fit_scaler:
            self.scaler = StandardScaler()
            self.X_scaled = self.scaler.fit_transform(X_numeric)
        else:
            self.scaler = None
            self.X_scaled = X_numeric

        # Convert to PyTorch tensors
        self.X_tensor = torch.tensor(self.X_scaled, dtype=torch.float32)
        self.y_tensor = torch.tensor(self.y, dtype=torch.long)

    def _encode_categorical(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Helper method to encode categorical features into consistent binary/one-hot columns.
        Uses static encoding to ensure shape consistency across different hospital client splits.
        """
        processed_df = df.copy()
        
        # Gender encoding
        processed_df["gender_M"] = (processed_df["gender"] == "M").astype(int)
        processed_df["gender_F"] = (processed_df["gender"] == "F").astype(int)
        
        # Admission Type encoding
        processed_df["adm_Emergency"] = (processed_df["admission_type"] == "Emergency").astype(int)
        processed_df["adm_Urgent"] = (processed_df["admission_type"] == "Urgent").astype(int)
        processed_df["adm_Elective"] = (processed_df["admission_type"] == "Elective").astype(int)
        
        # Drop original categories
        processed_df = processed_df.drop(columns=self.categorical_cols)
        return processed_df

    def __len__(self) -> int:
        return len(self.X_tensor)

    def __getitem__(self, idx: int) -> tuple:
        return self.X_tensor[idx], self.y_tensor[idx]

    def get_feature_dimension(self) -> int:
        """
        Returns the number of input features after preprocessing.
        """
        return self.X_tensor.shape[1]

if __name__ == "__main__":
    import os
    # Simple check script
    print("Testing HospitalClientDataset...")
    test_csv = "backend/data/partitions/client_1.csv"
    if os.path.exists(test_csv):
        dataset = HospitalClientDataset(test_csv, target_column="mortality")
        print(f"Dataset successfully loaded from {test_csv}")
        print(f"Total patients: {len(dataset)}")
        print(f"Feature dimension: {dataset.get_feature_dimension()}")
        X, y = dataset[0]
        print(f"First patient feature vector shape: {X.shape}")
        print(f"First patient label: {y}")
        print("Dataset checks passed!")
    else:
        print(f"Please run synthesizer.py and partitioner.py first to generate {test_csv}.")
