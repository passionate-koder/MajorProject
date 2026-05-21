import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import copy
from typing import Dict, OrderedDict

from .models import HealthcareMLP

class HospitalClient:
    """
    Simulates a local hospital node for Federated Learning.
    Handles its own data, local PyTorch model, and local training loop.
    """
    def __init__(
        self, 
        client_id: str, 
        dataset: Dataset, 
        batch_size: int = 32,
        learning_rate: float = 0.01,
        device: str = "cpu"
    ):
        self.client_id = client_id
        self.dataset = dataset
        self.batch_size = batch_size
        self.lr = learning_rate
        self.device = torch.device(device)
        
        # Split data into train (80%) and validation (20%)
        train_size = int(0.8 * len(dataset))
        val_size = len(dataset) - train_size
        self.train_dataset, self.val_dataset = torch.utils.data.random_split(
            dataset, [train_size, val_size]
        )
        
        self.train_loader = DataLoader(self.train_dataset, batch_size=self.batch_size, shuffle=True, drop_last=True)
        self.val_loader = DataLoader(self.val_dataset, batch_size=self.batch_size, shuffle=False)
        
        # Local model
        self.model = HealthcareMLP(input_dim=dataset.get_feature_dimension()).to(self.device)
        
        # Loss function
        self.criterion = nn.BCEWithLogitsLoss()

    def get_dataset_size(self) -> int:
        return len(self.train_dataset)
        
    def get_model_weights(self) -> OrderedDict[str, torch.Tensor]:
        return copy.deepcopy(self.model.state_dict())
        
    def set_model_weights(self, weights: OrderedDict[str, torch.Tensor]):
        self.model.load_state_dict(weights)

    def train_fedavg(self, global_weights: OrderedDict[str, torch.Tensor], epochs: int = 1) -> Dict:
        """Standard Federated Averaging local training step."""
        self.set_model_weights(global_weights)
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        
        self.model.train()
        total_loss = 0.0
        
        for epoch in range(epochs):
            for X_batch, y_batch in self.train_loader:
                X_batch, y_batch = X_batch.to(self.device), y_batch.to(self.device).float()
                
                optimizer.zero_grad()
                logits = self.model(X_batch).squeeze()
                
                # Handle single element batches which don't squeeze correctly for BCEWithLogitsLoss
                if logits.dim() == 0:
                    logits = logits.unsqueeze(0)
                    
                loss = self.criterion(logits, y_batch)
                loss.backward()
                optimizer.step()
                
                total_loss += loss.item()
                
        avg_loss = total_loss / (len(self.train_loader) * epochs)
        return {"loss": avg_loss}

    def train_ditto(self, global_weights: OrderedDict[str, torch.Tensor], lam: float = 0.1, epochs: int = 1) -> Dict:
        """
        Ditto Personalized FL local training step.
        The local model weights are regularized towards the global_weights via L2 penalty.
        We do NOT reset the local model weights to global weights at the start of each round,
        because Ditto learns a persistent personalized model.
        """
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        self.model.train()
        total_loss = 0.0
        
        # Move global weights to device for regularization computation
        global_weights_dev = {k: v.to(self.device) for k, v in global_weights.items()}
        
        for epoch in range(epochs):
            for X_batch, y_batch in self.train_loader:
                X_batch, y_batch = X_batch.to(self.device), y_batch.to(self.device).float()
                
                optimizer.zero_grad()
                logits = self.model(X_batch).squeeze()
                if logits.dim() == 0:
                    logits = logits.unsqueeze(0)
                    
                task_loss = self.criterion(logits, y_batch)
                
                # Add proximal term (L2 distance to global model)
                proximal_term = 0.0
                for name, param in self.model.named_parameters():
                    if name in global_weights_dev:
                        proximal_term += ((param - global_weights_dev[name]) ** 2).sum()
                
                loss = task_loss + (lam / 2.0) * proximal_term
                loss.backward()
                optimizer.step()
                
                total_loss += loss.item()
                
        avg_loss = total_loss / (len(self.train_loader) * epochs)
        return {"loss": avg_loss}

    def train_fedrep(self, global_body_weights: OrderedDict[str, torch.Tensor], epochs_head: int = 1, epochs_body: int = 1) -> Dict:
        """
        FedRep Personalized FL local training step.
        Phase 1: Freeze body (feature extractor), update head (classifier) for epochs_head.
        Phase 2: Freeze head, update body for epochs_body.
        """
        # Set the global feature extractor weights
        self.model.set_body_weights(global_body_weights)
        
        total_loss = 0.0
        
        # Phase 1: Train Head (Freeze Body)
        for param in self.model.feature_extractor.parameters():
            param.requires_grad = False
        for param in self.model.classifier.parameters():
            param.requires_grad = True
            
        optimizer_head = torch.optim.Adam(self.model.classifier.parameters(), lr=self.lr)
        self.model.train()
        for epoch in range(epochs_head):
            for X_batch, y_batch in self.train_loader:
                X_batch, y_batch = X_batch.to(self.device), y_batch.to(self.device).float()
                optimizer_head.zero_grad()
                logits = self.model(X_batch).squeeze()
                if logits.dim() == 0:
                    logits = logits.unsqueeze(0)
                loss = self.criterion(logits, y_batch)
                loss.backward()
                optimizer_head.step()
                total_loss += loss.item()
                
        # Phase 2: Train Body (Freeze Head)
        for param in self.model.feature_extractor.parameters():
            param.requires_grad = True
        for param in self.model.classifier.parameters():
            param.requires_grad = False
            
        optimizer_body = torch.optim.Adam(self.model.feature_extractor.parameters(), lr=self.lr)
        self.model.train()
        for epoch in range(epochs_body):
            for X_batch, y_batch in self.train_loader:
                X_batch, y_batch = X_batch.to(self.device), y_batch.to(self.device).float()
                optimizer_body.zero_grad()
                logits = self.model(X_batch).squeeze()
                if logits.dim() == 0:
                    logits = logits.unsqueeze(0)
                loss = self.criterion(logits, y_batch)
                loss.backward()
                optimizer_body.step()
                total_loss += loss.item()
                
        # Unfreeze all for evaluation/safety
        for param in self.model.parameters():
            param.requires_grad = True
            
        avg_loss = total_loss / (len(self.train_loader) * (epochs_head + epochs_body))
        return {"loss": avg_loss}

    def evaluate(self) -> Dict:
        """Evaluates the local model on the local validation set."""
        self.model.eval()
        total_loss = 0.0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for X_batch, y_batch in self.val_loader:
                X_batch, y_batch = X_batch.to(self.device), y_batch.to(self.device).float()
                logits = self.model(X_batch).squeeze()
                
                if logits.dim() == 0:
                    logits = logits.unsqueeze(0)
                    
                loss = self.criterion(logits, y_batch)
                total_loss += loss.item()
                
                preds = (torch.sigmoid(logits) > 0.5).float()
                correct += (preds == y_batch).sum().item()
                total += y_batch.size(0)
                
        accuracy = correct / total if total > 0 else 0.0
        avg_loss = total_loss / len(self.val_loader) if len(self.val_loader) > 0 else 0.0
        
        return {"val_loss": avg_loss, "val_accuracy": accuracy}
