import os
import json
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import Dict, Any

from backend.app.core.simulation_manager import manager

router = APIRouter()

class SimulationStartRequest(BaseModel):
    algorithm: str
    num_rounds: int = 5

class ConfigRequest(BaseModel):
    alpha: float
    target_column: str = "mortality"
    n_clients: int = 10

@router.post("/config")
async def set_config(request: ConfigRequest):
    """
    Dynamically configures clinical targets, client size, and re-partitions the base EHR dataset using Dirichlet skew.
    """
    try:
        from backend.data.synthesizer import ClinicalDataSynthesizer
        from backend.data.partitioner import DirichletClinicalPartitioner
        
        # 1. Generate full dataset (10,000 patients)
        synth = ClinicalDataSynthesizer(random_seed=42)
        df = synth.generate_patient_batch(10000)
        
        # 2. Partition using Dirichlet distribution
        partitioner = DirichletClinicalPartitioner(random_seed=42)
        client_dfs = partitioner.partition(
            df, 
            n_clients=request.n_clients, 
            alpha=request.alpha, 
            label_column="primary_diagnosis"
        )
        
        # 3. Save partitions to CSV
        partitioner.save_partitions(client_dfs, base_dir="backend/data/partitions")
        
        # 4. Clear old results to force new training runs
        results_dir = "backend/results"
        if os.path.exists(results_dir):
            for file in os.listdir(results_dir):
                if file.endswith("_history.json"):
                    try:
                        os.remove(os.path.join(results_dir, file))
                    except Exception:
                        pass
                        
        return {
            "status": "success",
            "message": "Configuration saved and dataset successfully re-partitioned!",
            "alpha": request.alpha,
            "target_column": request.target_column,
            "n_clients": request.n_clients
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/hospitals")
async def get_hospitals_data():
    """
    Returns demographic, diagnosis distributions, and outcomes for all partitioned hospital clients.
    """
    try:
        import pandas as pd
        import glob
        
        partitions_dir = "backend/data/partitions"
        csv_files = glob.glob(os.path.join(partitions_dir, "*.csv"))
        
        if not csv_files:
            return []
            
        hospitals_info = []
        for i, file_path in enumerate(sorted(csv_files)):
            df = pd.read_csv(file_path)
            total = len(df)
            
            # Category counts
            diag_counts = df["primary_diagnosis"].value_counts().to_dict()
            categories = {
                "General": int(diag_counts.get("General", 0)),
                "Cardiac": int(diag_counts.get("Cardiac", 0)),
                "Diabetic": int(diag_counts.get("Diabetic", 0)),
                "Respiratory": int(diag_counts.get("Respiratory", 0))
            }
            
            # Clinical outcomes
            mortality_count = int(df["mortality"].sum()) if "mortality" in df else 0
            readmission_count = int(df["readmission"].sum()) if "readmission" in df else 0
            
            hospitals_info.append({
                "id": f"Client_{i+1}",
                "name": f"Hospital {i+1}",
                "total_patients": total,
                "categories": categories,
                "mortality_count": mortality_count,
                "readmission_count": readmission_count,
                "mortality_rate": float(mortality_count / total) if total > 0 else 0.0,
                "readmission_rate": float(readmission_count / total) if total > 0 else 0.0
            })
            
        return hospitals_info
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/simulation/start")
async def start_simulation(request: SimulationStartRequest):
    """
    Starts a federated learning simulation in the background.
    """
    if request.algorithm.lower() not in ["fedavg", "ditto", "fedrep"]:
        raise HTTPException(status_code=400, detail="Invalid algorithm")
        
    try:
        manager.start_simulation(algorithm=request.algorithm.lower(), num_rounds=request.num_rounds)
        return {"message": "Simulation started", "status": "running"}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/simulation/metrics")
async def get_simulation_metrics():
    """
    Returns the real-time status and metrics of the currently running simulation.
    """
    return manager.get_status()

@router.get("/simulation/compare")
async def get_simulation_compare():
    """
    Returns the final saved histories for all algorithms for frontend visualization.
    """
    results_dir = "backend/results"
    comparisons = {}
    
    for algo in ["fedavg", "ditto", "fedrep"]:
        file_path = os.path.join(results_dir, f"{algo}_history.json")
        if os.path.exists(file_path):
            with open(file_path, "r") as f:
                comparisons[algo] = json.load(f)
        else:
            comparisons[algo] = None
            
    return comparisons
