import torch
from typing import List, Dict, OrderedDict
import copy

from .client_node import HospitalClient
from .models import HealthcareMLP

class FederatedServer:
    """
    Coordinates the federated learning simulation across multiple HospitalClient nodes.
    Maintains the global model and implements aggregation algorithms.
    """
    def __init__(self, clients: List[HospitalClient], input_dim: int = 16, device: str = "cpu"):
        self.clients = clients
        self.device = torch.device(device)
        self.global_model = HealthcareMLP(input_dim=input_dim).to(self.device)
        self.history = []

    def _aggregate_weights(self, client_weights: List[OrderedDict[str, torch.Tensor]], client_sizes: List[int]) -> OrderedDict[str, torch.Tensor]:
        """Performs federated averaging (FedAvg) aggregation weighted by dataset sizes."""
        total_size = sum(client_sizes)
        aggregated_weights = OrderedDict()
        
        for k in client_weights[0].keys():
            aggregated_weights[k] = torch.zeros_like(client_weights[0][k]).float()
            
            for i, weights in enumerate(client_weights):
                aggregated_weights[k] += weights[k] * (client_sizes[i] / total_size)
                
        return aggregated_weights

    def run_fedavg(self, num_rounds: int, epochs_per_round: int = 1, round_callback=None) -> List[Dict]:
        """Runs standard Federated Averaging."""
        print(f"--- Starting FedAvg Simulation ({num_rounds} rounds) ---")
        history = []
        
        for round_num in range(num_rounds):
            print(f"Round {round_num + 1}/{num_rounds}")
            client_weights = []
            client_sizes = []
            
            round_metrics = {"round": round_num + 1, "clients": []}
            
            global_weights = self.global_model.state_dict()
            
            for client in self.clients:
                # Train client on global weights
                train_metrics = client.train_fedavg(global_weights, epochs=epochs_per_round)
                
                # Get updated weights
                client_weights.append(client.get_model_weights())
                client_sizes.append(client.get_dataset_size())
                
                # Evaluate
                val_metrics = client.evaluate()
                
                round_metrics["clients"].append({
                    "client_id": client.client_id,
                    "train_loss": train_metrics["loss"],
                    "val_loss": val_metrics["val_loss"],
                    "val_accuracy": val_metrics["val_accuracy"]
                })
                
            # Aggregate and update global model
            new_global_weights = self._aggregate_weights(client_weights, client_sizes)
            self.global_model.load_state_dict(new_global_weights)
            
            # Logging average accuracy for this round
            avg_acc = sum(c["val_accuracy"] for c in round_metrics["clients"]) / len(self.clients)
            print(f"  > Avg Accuracy: {avg_acc:.4f}")
            
            if round_callback:
                round_callback(round_metrics)
                
            history.append(round_metrics)
            
        return history

    def run_ditto(self, num_rounds: int, lam: float = 0.1, epochs_per_round: int = 1, round_callback=None) -> List[Dict]:
        """Runs Ditto Personalized Federated Learning."""
        print(f"--- Starting Ditto PFL Simulation (lambda={lam}, {num_rounds} rounds) ---")
        history = []
        
        for round_num in range(num_rounds):
            print(f"Round {round_num + 1}/{num_rounds}")
            client_weights = []
            client_sizes = []
            
            round_metrics = {"round": round_num + 1, "clients": []}
            
            global_weights = self.global_model.state_dict()
            
            for client in self.clients:
                # Train client using Ditto regularization
                train_metrics = client.train_ditto(global_weights, lam=lam, epochs=epochs_per_round)
                
                # The 'local model' weights in client are the personalized ones.
                # In standard Ditto, we typically use the local personalized model weights 
                # to aggregate a new global model (or we maintain a separate global model variable locally).
                # For this prototype, we aggregate the personalized weights to form the new global prior.
                client_weights.append(client.get_model_weights())
                client_sizes.append(client.get_dataset_size())
                
                # Evaluate personalized model
                val_metrics = client.evaluate()
                
                round_metrics["clients"].append({
                    "client_id": client.client_id,
                    "train_loss": train_metrics["loss"],
                    "val_loss": val_metrics["val_loss"],
                    "val_accuracy": val_metrics["val_accuracy"]
                })
                
            # Aggregate
            new_global_weights = self._aggregate_weights(client_weights, client_sizes)
            self.global_model.load_state_dict(new_global_weights)
            
            avg_acc = sum(c["val_accuracy"] for c in round_metrics["clients"]) / len(self.clients)
            print(f"  > Avg Personalized Accuracy: {avg_acc:.4f}")
            
            if round_callback:
                round_callback(round_metrics)
                
            history.append(round_metrics)
            
        return history

    def run_fedrep(self, num_rounds: int, epochs_head: int = 1, epochs_body: int = 1, round_callback=None) -> List[Dict]:
        """Runs FedRep Personalized Federated Learning."""
        print(f"--- Starting FedRep PFL Simulation ({num_rounds} rounds) ---")
        history = []
        
        for round_num in range(num_rounds):
            print(f"Round {round_num + 1}/{num_rounds}")
            client_body_weights = []
            client_sizes = []
            
            round_metrics = {"round": round_num + 1, "clients": []}
            
            global_body_weights = self.global_model.get_body_weights()
            
            for client in self.clients:
                # Train client (updates head then body)
                train_metrics = client.train_fedrep(
                    global_body_weights, 
                    epochs_head=epochs_head, 
                    epochs_body=epochs_body
                )
                
                # Only aggregate the feature extractor (body) weights
                client_body_weights.append(client.model.get_body_weights())
                client_sizes.append(client.get_dataset_size())
                
                # Evaluate
                val_metrics = client.evaluate()
                
                round_metrics["clients"].append({
                    "client_id": client.client_id,
                    "train_loss": train_metrics["loss"],
                    "val_loss": val_metrics["val_loss"],
                    "val_accuracy": val_metrics["val_accuracy"]
                })
                
            # Aggregate ONLY body weights
            new_global_body_weights = self._aggregate_weights(client_body_weights, client_sizes)
            self.global_model.set_body_weights(new_global_body_weights)
            
            avg_acc = sum(c["val_accuracy"] for c in round_metrics["clients"]) / len(self.clients)
            print(f"  > Avg Personalized Accuracy: {avg_acc:.4f}")
            
            if round_callback:
                round_callback(round_metrics)
                
            history.append(round_metrics)
            
        return history
