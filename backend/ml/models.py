import torch
import torch.nn as nn
from typing import OrderedDict

class HealthcareMLP(nn.Module):
    """
    A generic Multi-Layer Perceptron (MLP) for binary classification of healthcare data.
    Designed with a separate 'feature_extractor' (body) and 'classifier' (head) to 
    support personalized federated learning algorithms like FedRep.
    """
    def __init__(self, input_dim: int = 16, hidden_dim: int = 64):
        super(HealthcareMLP, self).__init__()
        
        # The 'body' (Feature Extractor)
        self.feature_extractor = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.BatchNorm1d(hidden_dim),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.BatchNorm1d(hidden_dim // 2),
            nn.Dropout(0.2)
        )
        
        # The 'head' (Classifier)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim // 2, 1)
            # Sigmoid is generally applied in the loss function (BCEWithLogitsLoss) 
            # for numerical stability, so we output raw logits here.
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.feature_extractor(x)
        logits = self.classifier(features)
        return logits
        
    def get_body_weights(self) -> OrderedDict[str, torch.Tensor]:
        """Returns the weights of the feature extractor (body)."""
        return self.feature_extractor.state_dict()
        
    def get_head_weights(self) -> OrderedDict[str, torch.Tensor]:
        """Returns the weights of the classification layer (head)."""
        return self.classifier.state_dict()
        
    def set_body_weights(self, weights: OrderedDict[str, torch.Tensor]):
        """Sets the weights of the feature extractor (body)."""
        self.feature_extractor.load_state_dict(weights)
        
    def set_head_weights(self, weights: OrderedDict[str, torch.Tensor]):
        """Sets the weights of the classification layer (head)."""
        self.classifier.load_state_dict(weights)
