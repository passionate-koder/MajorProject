import os
import glob
import json
from .dataset import HospitalClientDataset
from .client_node import HospitalClient
from .federated_server import FederatedServer

def run_simulation(
    data_dir: str = "backend/data/partitions", 
    algorithm: str = "fedavg", 
    num_rounds: int = 10,
    device: str = "cpu",
    round_callback=None
):
    """
    Main entry point to run a federated learning simulation.
    """
    print(f"Loading client datasets from {data_dir}...")
    csv_files = glob.glob(os.path.join(data_dir, "*.csv"))
    
    if not csv_files:
        print(f"Error: No CSV files found in {data_dir}. Did you run the partitioner?")
        return
        
    clients = []
    
    for i, csv_file in enumerate(sorted(csv_files)):
        client_id = f"Client_{i+1}"
        dataset = HospitalClientDataset(csv_file, target_column="mortality")
        
        client = HospitalClient(
            client_id=client_id,
            dataset=dataset,
            batch_size=32,
            learning_rate=0.01,
            device=device
        )
        clients.append(client)
        
    print(f"Initialized {len(clients)} clients.")
    
    # Feature dimension should be the same for all clients
    input_dim = clients[0].dataset.get_feature_dimension()
    
    server = FederatedServer(clients=clients, input_dim=input_dim, device=device)
    
    if algorithm.lower() == "fedavg":
        history = server.run_fedavg(num_rounds=num_rounds, epochs_per_round=1, round_callback=round_callback)
    elif algorithm.lower() == "ditto":
        history = server.run_ditto(num_rounds=num_rounds, lam=0.1, epochs_per_round=1, round_callback=round_callback)
    elif algorithm.lower() == "fedrep":
        history = server.run_fedrep(num_rounds=num_rounds, epochs_head=1, epochs_body=1, round_callback=round_callback)
    else:
        raise ValueError(f"Unknown algorithm: {algorithm}")
        
    # Save results
    results_dir = "backend/results"
    os.makedirs(results_dir, exist_ok=True)
    results_file = os.path.join(results_dir, f"{algorithm.lower()}_history.json")
    
    with open(results_file, "w") as f:
        json.dump(history, f, indent=4)
        
    print(f"Simulation complete. Results saved to {results_file}")
    
if __name__ == "__main__":
    # Example usage:
    # python -m backend.ml.simulate
    print("--- Starting FedAvg ---")
    run_simulation(algorithm="fedavg", num_rounds=5)
    
    print("\n--- Starting Ditto ---")
    run_simulation(algorithm="ditto", num_rounds=5)
    
    print("\n--- Starting FedRep ---")
    run_simulation(algorithm="fedrep", num_rounds=5)
