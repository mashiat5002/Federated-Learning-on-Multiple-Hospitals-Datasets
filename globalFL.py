import os
import sys
from copy import deepcopy
from pathlib import Path
import importlib.util

import torch
import torch.nn as nn
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR

# Ensure preprocess.py can be imported regardless of the cwd
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

# from preprocess import preprocess_data

HOSPITAL_CONFIG = [
    {"key": "A", "folder": "Hospital A", "dataset": "Heart_attack_dataset_set_A.csv"},
    {"key": "B", "folder": "Hospital B", "dataset": "Heart_attack_dataset_set_B.csv"},
    {"key": "C", "folder": "Hospital C", "dataset": "Heart_attack_dataset_set_C.csv"},
    {"key": "D", "folder": "Hospital D", "dataset": "Heart_attack_dataset_set_D.csv"},
]


def load_hospital_module(folder_name, module_key):
    """Dynamically load each hospital's fl.py so imports do not collide."""
    module_path = BASE_DIR / folder_name / "fl.py"
    module_name = f"hospital_{module_key.lower()}_fl"
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


HOSPITAL_MODULES = {
    cfg["key"]: load_hospital_module(cfg["folder"], cfg["key"]) for cfg in HOSPITAL_CONFIG
}


# --- Example model (binary classification) ---
class SimpleNN(nn.Module):
    def __init__(self, input_dim):
        super(SimpleNN, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.BatchNorm1d(256),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.SiLU(),
            nn.Dropout(0.05),
            nn.Linear(64, 1),
        )
        
    def forward(self, x):
        return self.net(x)

# --- Federated averaging ---
def federated_average(weight_list):
    """Average model weights from multiple hospitals"""
    avg_weights = deepcopy(weight_list[0])
    for key in avg_weights.keys():
        for i in range(1, len(weight_list)):
            avg_weights[key] += weight_list[i][key]
        avg_weights[key] = avg_weights[key] / len(weight_list)
    return avg_weights

# --- Main federated training ---
def main_federated_training(input_dim=None, epochs=5, rounds=5):
    if input_dim is None:
        input_dim = infer_input_dim()

    global_model = SimpleNN(input_dim)

    for round_idx in range(rounds):
        print(f"--- Communication Round {round_idx + 1}/{rounds} ---")
        weight_list = []
        for cfg in HOSPITAL_CONFIG:
            module = HOSPITAL_MODULES[cfg["key"]]
            train_fn = getattr(module, f"local_train_{cfg['key']}")
            weight_list.append(train_fn(deepcopy(global_model), epochs=epochs))

        global_weights = federated_average(weight_list)
        global_model.load_state_dict(global_weights)
        print("Federated aggregation done. Global model updated.\n")

    # Evaluate global model locally at each hospital
    for cfg in HOSPITAL_CONFIG:
        module = HOSPITAL_MODULES[cfg["key"]]
        eval_fn = getattr(module, f"evaluate_{cfg['key']}")
        acc = eval_fn(global_model)
        print(f"Hospital {cfg['key']} - Global Model Accuracy: {acc:.4f}")

    return global_model

# --- Helper to infer input dimension ---
def infer_input_dim():
    """Read one dataset A to determine the feature dimension for all Hospital Data."""
    module = HOSPITAL_MODULES["A"]
    infer_fn = getattr(module, f"infer_input_dim_X")
    return infer_fn()

# --- Run global federated learning ---
if __name__ == "__main__":
    input_dim = infer_input_dim()
    global_model = main_federated_training(
        input_dim=input_dim,
        epochs=6,
        rounds=5,
    )
