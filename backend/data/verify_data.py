import os
import sys

# Ensure backend folder is in the python path
sys.path.append(os.path.abspath(os.path.dirname(os.path.dirname(__file__))))

from data.synthesizer import ClinicalDataSynthesizer
from data.partitioner import DirichletClinicalPartitioner
from ml.dataset import HospitalClientDataset

def run_phase_1_verification():
    print("==================================================")
    # 1. Synthesize Data
    print("STEP 1: Synthesizing patient records...")
    synthesizer = ClinicalDataSynthesizer(random_seed=42)
    df = synthesizer.generate_patient_batch(n_patients=10000)
    csv_path = synthesizer.save_synthetic_data(df)
    
    # 2. Partition Data
    print("\nSTEP 2: Partitioning dataset among simulated hospitals using Dirichlet(alpha=0.5)...")
    partitioner = DirichletClinicalPartitioner(random_seed=42)
    n_clients = 10
    alpha = 0.5
    
    client_dfs = partitioner.partition(df, n_clients=n_clients, alpha=alpha)
    partitioner.save_partitions(client_dfs)
    
    # 3. Print Distribution Report
    print("\nSTEP 3: Generating hospital distribution report...")
    report_df = partitioner.generate_partition_report(client_dfs)
    print(report_df.to_string(index=False))
    
    # 4. Load PyTorch Dataset for Hospital 1
    print("\nSTEP 4: Loading Hospital 1 dataset into PyTorch wrapper...")
    hospital_1_csv = "backend/data/partitions/client_1.csv"
    
    dataset = HospitalClientDataset(hospital_1_csv, target_column="mortality")
    print(f"Hospital 1 Dataset loaded successfully!")
    print(f"  - Number of local patient records: {len(dataset)}")
    print(f"  - Feature vector size: {dataset.get_feature_dimension()}")
    
    X, y = dataset[0]
    print(f"  - Sample feature vector shape: {X.shape}")
    print(f"  - Sample label: {y}")
    
    # Simple validation assertions
    assert len(dataset) > 0, "Client dataset should not be empty!"
    assert dataset.get_feature_dimension() == 16, f"Expected 16 features, got {dataset.get_feature_dimension()}!"
    
    print("\n==================================================")
    print("*** PHASE 1 VERIFICATION SUCCESSFUL! ***")
    print("==================================================")

if __name__ == "__main__":
    run_phase_1_verification()
