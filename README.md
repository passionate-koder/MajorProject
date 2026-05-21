# Personalized Federated Learning for Healthcare (PFL)

**Name:** MediFed

**Title:** Handling heterogeneous data for privacy‑preserving collaborative AI training in healthcare

**Short Name:** PFL

Welcome to the Personalized Federated Learning (PFL) simulation platform! 

This project is a prototype designed to show how multiple hospitals can work together to train a smart Artificial Intelligence (AI) model without actually sharing any private patient files with each other. 

By using custom algorithms (like Ditto and FedRep), each hospital gets a personalized AI model that fits its own patient population perfectly, while still benefiting from the collective knowledge of all the other hospitals in the network.

---

## What is Federated Learning in simple terms?

Imagine 10 different hospitals want an AI to predict patient risk (like who is at high risk of heart failure). 
- **The Problem:** They cannot combine their patient files into one big database because patient data is private. Furthermore, different hospitals treat different kinds of patients (e.g., one is a specialized cardiac clinic, another is a general hospital).
- **The Solution (Federated Learning):** Each hospital trains an AI model locally on its own computer. They send only their model's "lessons" (weights), not the actual patient files, to a central coordinator. The coordinator averages these lessons together and sends a smarter model back to everyone.
- **The Upgrade (Personalization):** Standard federated learning makes a "one-size-fits-all" model. Personalized Federated Learning allows each hospital to customize the global model slightly so it fits its unique patients (e.g., adapting it to cardiac skews) while keeping everything secure.

---

## Project Modules: How it works under the hood

The codebase is split into four simple, modular parts:

### 1. The Web Dashboard (Frontend)
- **What it is:** The visual control panel built with Next.js (React) and styled with responsive glassmorphic CSS.
- **What it does:** 
  - **Dashboard:** Choose an algorithm (FedAvg, Ditto, or FedRep) and start the training, watching accuracies climb live on beautiful charts.
  - **Settings:** Adjust the number of hospitals, select which clinical task to predict (Mortality vs. Readmission), or slide the "skew" parameter to distribute patient profiles.
  - **Hospitals Profile:** Peer into each hospital to see its patient count and exact disease distribution.

### 2. The Orchestration Server (Backend)
- **What it is:** A lightweight FastAPI web server running on Python.
- **What it does:** Acts as the bridge between the Web Dashboard and the heavy Machine Learning code. It starts background threads when you click "Start", logs metrics, and serves hospital profiles.

### 3. The Machine Learning Core (ML Core)
- **What it is:** A deep learning setup powered by PyTorch.
- **What it does:** Contains the neural network models and the local training loops that run inside each hospital. It implements the three training methods:
  - **FedAvg (Baseline):** Averages everyone's models directly.
  - **Ditto (Personalized):** Keeps a local personalized model close to, but slightly adapted from, the global averaged model.
  - **FedRep (Personalized):** Cooperatively trains the main body of the neural network globally, but keeps the final prediction layer fully local and unique to each hospital.

### 4. The Data Synthesizer & Partitioner (Data Layer)
- **What it is:** A smart medical data generator.
- **What it does:** 
  - **Synthesizer:** Generates 10,000 highly realistic synthetic patient records (age, vitals, labs, diagnoses, and outcomes like mortality or readmission).
  - **Partitioner:** Splits the 10,000 patients across hospitals using a Dirichlet math distribution. By changing the alpha value in settings, you can skew which diseases hospitals get, simulating specialized clinics.

---

## How to Run the Prototype

To run the application locally on your machine, you need to start both the Python backend server and the Next.js web interface.

### 1. Start the Python Backend API
The backend runs on port 8008 to avoid common Windows system port conflicts.

**If you are using PowerShell (Windows):**
```powershell
# 1. Navigate to the project root directory
cd c:\Users\LENOVO\Desktop\project

# 2. Activate the virtual environment
.\backend\.venv\Scripts\Activate.ps1

# 3. Run the backend server
python -m backend.app.main
```

**If you are using Git Bash:**
```bash
cd /c/Users/LENOVO/Desktop/project
source backend/.venv/Scripts/activate
python -m backend.app.main
```

**If you are using standard Windows Command Prompt (cmd):**
```cmd
cd c:\Users\LENOVO\Desktop\project
call backend\.venv\Scripts\activate.bat
python -m backend.app.main
```

---

### 2. Start the Frontend Web Dashboard
Next.js runs the web dashboard on port 3000. Open a second terminal window and run:

```powershell
# 1. Navigate to the frontend directory
cd c:\Users\LENOVO\Desktop\project\frontend

# 2. Start the development server
npm run dev
```

---

### 3. Open the Dashboard in your Browser
Once both terminals are running, open your web browser and go to:

http://localhost:3000

You are now ready to experiment with personalized federated learning! Jump into the Settings or Hospitals tabs to customize the data layout, then start a simulation on the Dashboard and compare results!
