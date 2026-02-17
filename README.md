## Federated Learning for Heart Attack Risk Prediction

This project implements a **federated learning (FL) pipeline** for **heart‑attack risk prediction** across multiple hospitals, without centralizing patient data. Each “hospital” trains a local PyTorch model on its own dataset, and a global model is learned via federated averaging, showing how privacy‑preserving ML can work in a realistic healthcare setting.

The codebase is intentionally compact and readable, making it ideal as a **portfolio piece** to showcase skills in:
- **Machine Learning & Deep Learning (PyTorch, sklearn, feature engineering)**
- **Federated Learning concepts and implementation**
- **Data preprocessing & pipeline design for tabular health data**

---

## Project Highlights

- **Realistic FL setup with 4 hospitals** (`Hospital A`, `Hospital B`, `Hospital C`, `Hospital D`) each owning its own heart‑attack dataset.
- **Global neural network model** trained via **federated averaging** (`globalFL.py`) instead of central training.
- **Rich preprocessing & feature selection pipeline** in `preprocess.py`:
  - Data cleaning & normalization
  - Encoding of categorical & geographical features
  - Multiple feature selection strategies (correlation pruning, Chi‑square, ANOVA, RFE, decision tree importance)
  - Optional PCA components
- **Synthetic but realistic heart data generator** (`create.py`) to create large‑scale datasets.
- **GPU‑aware training** (uses CUDA automatically if available).

---

## Federated Learning Architecture Diagram

![Federated Learning Architecture](public/FL%20diagram1.png)

- **Hospitals A–D** train their models **locally** on private heart‑attack datasets.
- After each local training phase, **only model weights/updates** are sent to the central server (no raw patient data leaves the hospital).
- The server performs **federated averaging** on these local models to create an updated **global model**, which is then shared back with all hospitals.
- This loop repeats for several communication rounds, improving the global model while preserving data privacy.

---

## Repository Structure

- **`globalFL.py`**  
  Orchestrates the federated learning process:
  - Defines the global model architecture (`SimpleNN`) in PyTorch.
  - Dynamically loads each hospital’s `fl.py` as a separate module.
  - Runs multiple **communication rounds**, where:
    - Each hospital performs local training (`local_train_A/B/C/D`).
    - The server performs **federated averaging** over model weights (`federated_average`).
    - The updated global model is evaluated at each hospital (`evaluate_A/B/C/D`).

- **`preprocess.py`**  
  Central preprocessing pipeline for all hospitals:
  - Drops duplicates and irrelevant identifiers (e.g. `Patient ID`).
  - Cleans binary columns (e.g. `Diabetes`, `Family History`, `Obesity`, `Heart Attack Risk`).
  - Parses and normalizes blood pressure, BMI, lifestyle, and geo features.
  - Encodes categorical fields (`Sex`, `Diet`, `Country`, `Continent`, `Hemisphere`).
  - Applies:
    - Correlation‑based feature pruning
    - `SelectKBest` with **Chi‑square** and **ANOVA F‑test**
    - **RFE with Logistic Regression**
    - **DecisionTreeClassifier** for feature importance
  - Normalizes features (`StandardScaler`) and can add **PCA** components.
  - Ensures **feature alignment** across hospitals via a shared `SELECTED_FEATURES` list so every client and the server operate on the same feature space.

- **`Hospital A/B/C/D/fl.py`**  
  Local training & evaluation code for each hospital:
  - Loads its own CSV (`Heart_attack_dataset_set_X.csv`).
  - Calls `preprocess_data` to get aligned features and labels.
  - Splits into train/test with `train_test_split`.
  - Wraps data in PyTorch `TensorDataset` and `DataLoader`.
  - Implements:
    - `local_train_X(model, epochs=..., lr=...)` – trains a copy of the global model locally and returns weights.
    - `evaluate_X(global_model)` – evaluates the global model on that hospital’s test data and returns accuracy.
  - `Hospital A` also exposes `infer_input_dim_X()` used to infer the correct input dimension for the global model.

- **`create.py`**  
  Synthetic data generator:
  - Creates tens of thousands of realistic patient records with:
    - Demographics (age, sex, income, country/continent/hemisphere)
    - Clinical indicators (cholesterol, blood pressure, heart rate, diabetes, obesity, triglycerides, BMI)
    - Lifestyle factors (smoking, alcohol, diet, exercise, sedentary hours, sleep, stress, physical activity)
  - Constructs a **risk score** from these features and labels each row with `Heart Attack Risk` (0/1).
  - Saves to CSV (e.g. `Heart_attack_dataset_set_D.csv`) to simulate a hospital’s private database.

---

## Model & Federated Learning Design

- **Model (`SimpleNN`)**
  - Multi‑layer fully connected network:
    - Linear → BatchNorm1d → SiLU → Dropout
    - Repeated hidden layers with 256 → 128 → 64 units
    - Final output layer: 1 logit for binary classification (`Heart Attack Risk`).
  - Uses **BCEWithLogitsLoss** in the local hospital trainers.

- **Federated Learning Loop (`main_federated_training`)**
  - For each **communication round**:
    1. Broadcast the current global model to each hospital.
    2. Each hospital runs `local_train_X` on its private dataset and returns updated weights.
    3. Server aggregates all client weights via `federated_average`.
    4. Global model parameters are updated.
  - After all rounds, each hospital runs `evaluate_X` on its local test set:
    - Reports **global model accuracy per hospital**, revealing how well the model generalizes across heterogeneous data.

---

## Getting Started

### 1. Environment Setup

**Python version:** 3.9+ recommended.

Install dependencies (example using `pip`):

```bash
pip install torch scikit-learn pandas numpy
```

If you want GPU acceleration, install a CUDA‑enabled build of PyTorch from the official PyTorch site.

---

### 2. Data Preparation

The repository already includes example CSVs for each hospital:
- `Hospital A/Heart_attack_dataset_set_A.csv`
- `Hospital B/Heart_attack_dataset_set_B.csv`
- `Hospital C/Heart_attack_dataset_set_C.csv`
- `Hospital D/Heart_attack_dataset_set_D.csv`

To **regenerate synthetic data** (or create a new dataset variant), run:

```bash
python create.py
```

This will generate a new heart‑attack dataset CSV in the project directory; you can copy or adapt it for any hospital folder.

---

### 3. Running Federated Training

From the project root, simply run:

```bash
python globalFL.py
```

What you’ll see:
- Logs per **communication round** showing progression of federated training.
- After training, printed **accuracy scores** of the final global model on each hospital’s test data:
  - `Hospital A - Global Model Accuracy: ...`
  - `Hospital B - Global Model Accuracy: ...`
  - `Hospital C - Global Model Accuracy: ...`
  - `Hospital D - Global Model Accuracy: ...`

These metrics demonstrate how well a single global model performs across **non‑identically distributed (non‑IID)** datasets from different institutions.

---



## Possible Extensions

If you want to extend this project further (or discuss in an interview), here are some next steps:

- **Advanced FL strategies**
  - Weighted federated averaging based on dataset sizes.
  - Differential privacy or secure aggregation for stronger privacy guarantees.
  - Personalized models (e.g., fine‑tuning global model per hospital).


- **Engineering enhancements**
  - CLI or config file for hyperparameters (rounds, epochs, learning rate).
  - Logging and experiment tracking (e.g., MLflow, Weights & Biases).
  - Containerization (Docker) and deployment of the FL server/client processes.

---


