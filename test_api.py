from fastapi.testclient import TestClient
from backend.app.main import app
import time

client = TestClient(app)

def test_api():
    print("Testing Root Endpoint...")
    response = client.get("/")
    assert response.status_code == 200
    print("Root response:", response.json())
    
    print("\nTesting Config Endpoint...")
    response = client.post("/api/config", json={"alpha": 0.5, "target_column": "mortality"})
    assert response.status_code == 200
    print("Config response:", response.json())
    
    print("\nTesting Simulation Start Endpoint (FedAvg, 1 round)...")
    response = client.post("/api/simulation/start", json={"algorithm": "fedavg", "num_rounds": 1})
    assert response.status_code == 200
    print("Start response:", response.json())
    
    print("\nPolling Simulation Metrics...")
    # Poll a few times
    for i in range(5):
        time.sleep(1)
        response = client.get("/api/simulation/metrics")
        data = response.json()
        print(f"Poll {i+1} status: {data['status']}, current_round: {data.get('current_round')}")
        if data["status"] in ["completed", "error"]:
            break
            
    print("\nTesting Compare Endpoint...")
    response = client.get("/api/simulation/compare")
    assert response.status_code == 200
    data = response.json()
    print("Compare keys available:", list(data.keys()))
    print("FedAvg history length:", len(data.get("fedavg", [])) if data.get("fedavg") else "None")
    
    print("\nAll tests passed successfully!")

if __name__ == "__main__":
    test_api()
