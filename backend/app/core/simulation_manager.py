import threading
import time
from typing import Dict, Any, Optional

from backend.ml.simulate import run_simulation

class SimulationManager:
    """
    Manages federated learning simulation tasks in the background.
    Tracks state, metrics, and history for the API to poll.
    """
    def __init__(self):
        self.status = "idle"  # idle, running, completed, error
        self.current_metrics = None
        self.history = []
        self.algorithm = None
        self.num_rounds = 0
        self.error_message = None
        self._thread = None

    def start_simulation(self, algorithm: str, num_rounds: int, data_dir: str = "backend/data/partitions"):
        if self.status == "running":
            raise ValueError("A simulation is already running.")
            
        self.algorithm = algorithm
        self.num_rounds = num_rounds
        self.status = "running"
        self.history = []
        self.current_metrics = None
        self.error_message = None
        
        self._thread = threading.Thread(
            target=self._run_wrapper, 
            args=(algorithm, num_rounds, data_dir),
            daemon=True
        )
        self._thread.start()

    def _round_callback(self, round_metrics: Dict):
        """Called by the ML core at the end of each round."""
        self.current_metrics = round_metrics
        self.history.append(round_metrics)

    def _run_wrapper(self, algorithm: str, num_rounds: int, data_dir: str):
        try:
            run_simulation(
                data_dir=data_dir,
                algorithm=algorithm,
                num_rounds=num_rounds,
                round_callback=self._round_callback
            )
            self.status = "completed"
        except Exception as e:
            self.status = "error"
            self.error_message = str(e)
            print(f"Simulation Error: {e}")

    def get_status(self) -> Dict[str, Any]:
        return {
            "status": self.status,
            "algorithm": self.algorithm,
            "num_rounds": self.num_rounds,
            "current_round": self.current_metrics["round"] if self.current_metrics else 0,
            "current_metrics": self.current_metrics,
            "history": self.history,
            "error": self.error_message
        }

# Global instance for the FastAPI app to use
manager = SimulationManager()
