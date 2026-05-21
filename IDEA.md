# What to Build: Personalized Federated Learning for Healthcare

## The Core Idea
- Multiple hospitals (simulated as clients) collaborate to train ML models **without sharing raw patient data**
- Instead of forcing one global model on everyone, each hospital gets a **personalized model** tuned to its own patient population
- A central server **coordinates** the learning without ever seeing actual patient records

---

## What You're Actually Building

### The Data Layer
- Take a public healthcare dataset (e.g., **eICU** or **MIMIC-IV**)
- Split it into **N heterogeneous client partitions** using Dirichlet distribution to simulate realistic hospital differences
- Each simulated hospital has a **skewed patient population** (e.g., Client 1 is 80% diabetic cases, Client 2 is 70% cardiac cases)

### The Federated Training System
- A **central server** that holds no data — only aggregates model weights
- **10–20 simulated hospital clients**, each training locally on their own slice
- Implement **FedAvg as your baseline** first, then layer on personalization

### The Personalization Mechanism (Your Core Contribution)
- Implement **at least one** of these techniques and compare:
  - **Ditto** — each client trains a global model + a separate local model simultaneously
  - **FedRep** — federate only the feature extractor (backbone); keep the final classification head local
  - **Per-FedAvg** — uses MAML-style meta-learning so the global model is a good **starting point** for quick local fine-tuning
- Optionally propose a **small modification** to one of these (e.g., adaptive local epochs based on client data size)

### The Evaluation Dashboard
- Plot **accuracy per client** across training rounds
- Compare: `Centralized` vs `FedAvg` vs `Your Personalized Method`
- Show that your method reduces **per-client accuracy variance** (fairer across hospitals)
- Test under different heterogeneity levels (vary Dirichlet `alpha`)

---

## What the Final Prototype Looks Like

- A **Python codebase** (using Flower framework) that simulates the entire federated system on your laptop
- A **trained personalized model per client** at the end of federation
- A **results notebook** with graphs showing your method outperforms FedAvg on heterogeneous splits
- A **simple UI or CLI** to configure number of clients, heterogeneity level, and algorithm choice *(optional but impressive)*

---

## The Story You're Telling
> *"Standard federated learning fails when hospitals have different patient distributions. I built a personalized FL system where each hospital gets a model adapted to its own population — improving both accuracy and fairness — while keeping all patient data private."*