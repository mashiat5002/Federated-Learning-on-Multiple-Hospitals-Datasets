# %%
import sys
from pathlib import Path

MODULE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = MODULE_DIR.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from preprocess import preprocess_data
import pandas as pd
from sklearn.model_selection import train_test_split
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# %%
# %% Load and preprocess data
DATASET_PATH = MODULE_DIR / "Heart_attack_dataset_set_A.csv"
df = pd.read_csv(DATASET_PATH, encoding='ISO-8859-1')
X, y = preprocess_data(df)

# %%
# Split train/test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# %%
# Convert to tensors
X_train_tensor = torch.tensor(X_train.values, dtype=torch.float32)
y_train_tensor = torch.tensor(y_train.values, dtype=torch.float32).unsqueeze(1)
train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)

X_test_tensor = torch.tensor(X_test.values, dtype=torch.float32)
y_test_tensor = torch.tensor(y_test.values, dtype=torch.float32).unsqueeze(1)
test_dataset = TensorDataset(X_test_tensor, y_test_tensor)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

# %%
# %% Local training function
def local_train_A(model, epochs=5, lr=1e-3):
    model = model.to(device)
    model.train()
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    criterion = nn.BCEWithLogitsLoss()
    
    for _ in range(epochs):
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            out = model(xb)
            loss = criterion(out, yb)
            loss.backward()
            optimizer.step()
    
    # Return model weights only
    return {k: v.cpu().clone() for k, v in model.state_dict().items()}

# %%
# %% Local evaluation function
def evaluate_A(global_model):
    global_model = global_model.to(device)
    global_model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for xb, yb in test_loader:
            xb, yb = xb.to(device), yb.to(device)
            logits = global_model(xb)
            probs = torch.sigmoid(logits)
            predicted = (probs >= 0.5).float()
            correct += (predicted == yb).sum().item()
            total += yb.size(0)
    return correct / total


# inference of dataset shape for global
def infer_input_dim_X():
    """Read one dataset to determine the feature dimension."""

    from pathlib import Path

    BASE_DIR = Path(__file__).resolve().parent
    csv_path = BASE_DIR / "Heart_attack_dataset_set_A.csv"

    df = pd.read_csv(csv_path, encoding="ISO-8859-1")
    X, _ = preprocess_data(df)
    return X.shape[1]

