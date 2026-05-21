import os
import shutil
import numpy as np
import pandas as pd

class DirichletClinicalPartitioner:
    """
    Partitions a clinical dataset across multiple simulated client hospitals using a Dirichlet distribution.
    By varying the concentration parameter 'alpha', it creates realistic heterogeneous (non-IID) 
    disease splits across the hospitals.
    """

    def __init__(self, random_seed: int = 42):
        self.random_seed = random_seed
        np.random.seed(self.random_seed)

    def partition(
        self, 
        df: pd.DataFrame, 
        n_clients: int = 10, 
        alpha: float = 0.5, 
        label_column: str = "primary_diagnosis"
    ) -> dict:
        """
        Partitions the DataFrame indices using Dirichlet distribution.
        
        Args:
            df: Input patient DataFrame.
            n_clients: Number of simulated client hospitals.
            alpha: Dirichlet concentration parameter (lower = more heterogeneous/skewed, higher = more IID).
            label_column: The categorical column to partition by.
            
        Returns:
            A dictionary mapping client_id (int 0..N-1) to a DataFrame slice.
        """
        print(f"Partitioning dataset among {n_clients} hospitals using Dirichlet(alpha={alpha})...")
        
        # Get unique classes
        classes = df[label_column].unique()
        n_classes = len(classes)
        
        # Group indices by class
        class_indices = {c: df[df[label_column] == c].index.values.copy() for c in classes}
        
        # We will hold list of indices for each client
        client_indices = [[] for _ in range(n_clients)]
        
        # For each class, split its indices using Dirichlet distribution
        for c in classes:
            indices = class_indices[c]
            np.random.shuffle(indices)
            
            # Draw proportions from Dirichlet distribution
            proportions = np.random.dirichlet([alpha] * n_clients)
            
            # Convert proportions to counts
            counts = np.round(proportions * len(indices)).astype(int)
            
            # Adjust rounding errors so the counts sum exactly to the number of indices
            diff = len(indices) - sum(counts)
            if diff != 0:
                # Add/subtract the difference to the largest client count to avoid index out of bound issues
                idx = np.argmax(counts)
                counts[idx] = max(0, counts[idx] + diff)
            
            # Distribute indices
            current_start = 0
            for client_id in range(n_clients):
                count = counts[client_id]
                client_indices[client_id].extend(indices[current_start : current_start + count])
                current_start += count
                
        # Gather DataFrames
        client_dfs = {}
        for client_id in range(n_clients):
            indices = client_indices[client_id]
            np.random.shuffle(indices) # Shuffle client local records
            client_dfs[client_id] = df.loc[indices].copy()
            
        return client_dfs

    def save_partitions(self, client_dfs: dict, base_dir: str = "backend/data/partitions") -> None:
        """
        Saves client partitions into CSV files inside a target directory.
        """
        if os.path.exists(base_dir):
            shutil.rmtree(base_dir)
        os.makedirs(base_dir, exist_ok=True)
        
        for client_id, client_df in client_dfs.items():
            file_path = os.path.join(base_dir, f"client_{client_id + 1}.csv")
            client_df.to_csv(file_path, index=False)
            
        print(f"Saved {len(client_dfs)} client partitions to {base_dir}/")

    def generate_partition_report(self, client_dfs: dict, label_column: str = "primary_diagnosis") -> pd.DataFrame:
        """
        Returns a summary report showcasing the class distribution for each simulated hospital.
        """
        report_data = []
        for client_id, client_df in client_dfs.items():
            counts = client_df[label_column].value_counts()
            total = len(client_df)
            
            client_report = {
                "Hospital": f"Hospital_{client_id + 1}",
                "Total_Patients": total,
            }
            
            # Get percentages for each class
            for c in counts.index:
                client_report[f"{c}_count"] = counts[c]
                client_report[f"{c}_pct"] = f"{(counts[c] / total):.1%}" if total > 0 else "0.0%"
                
            report_data.append(client_report)
            
        report_df = pd.DataFrame(report_data).fillna(0)
        return report_df

if __name__ == "__main__":
    # Test partitioning using synthesizer
    from synthesizer import ClinicalDataSynthesizer
    
    # 1. Synthesize base dataset
    synth = ClinicalDataSynthesizer(random_seed=42)
    df = synth.generate_patient_batch(1000) # Small batch for testing
    
    # 2. Partition
    partitioner = DirichletClinicalPartitioner(random_seed=42)
    
    # Run with alpha = 0.5 (heterogeneous)
    client_dfs_hetero = partitioner.partition(df, n_clients=5, alpha=0.5)
    report_hetero = partitioner.generate_partition_report(client_dfs_hetero)
    
    print("\n--- SKED PARTICIPATION REPORT (ALPHA = 0.5) ---")
    print(report_hetero.to_string(index=False))
    
    # Run with alpha = 100.0 (homogeneous / IID)
    client_dfs_iid = partitioner.partition(df, n_clients=5, alpha=100.0)
    report_iid = partitioner.generate_partition_report(client_dfs_iid)
    
    print("\n--- IID PARTICIPATION REPORT (ALPHA = 100.0) ---")
    print(report_iid.to_string(index=False))
    
    # Save heterogeneous splits
    partitioner.save_partitions(client_dfs_hetero)
