
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, r2_score
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import warnings
import os

# Suppress technical warnings to keep the report output clean
warnings.filterwarnings('ignore')

# Set random seeds to ensure the results (RMSE/MAE) are identical every time you run it
np.random.seed(42)
torch.manual_seed(42)

# =================================================================
# PART 1: EXPLORATORY DATA ANALYSIS (EDA)
# =================================================================
# Why: We must understand the statistics of the SEMAINE dataset before modeling.
print("PART 1: EXPLORATORY DATA ANALYSIS (EDA)")

# Load the project datasets (70k training samples)
train_data = pd.read_csv('visual_train_features.csv')
val_data = pd.read_csv('visual_val_features.csv')
test_data = pd.read_csv('visual_test_features.csv')

# Identify the target column (Valence) - usually the last column in the CSV
TARGET_COL = train_data.columns[-1]
print(f"Target variable identified: {TARGET_COL}")

# Separate Input Features (X) from Target Labels (y)
X_train = train_data.drop(columns=[TARGET_COL])
y_train = train_data[TARGET_COL].values
X_val = val_data.drop(columns=[TARGET_COL])
y_val = val_data[TARGET_COL].values

print(f"Dataset loaded: {X_train.shape[1]} visual features across {len(train_data)} samples.")

# =================================================================
# PART 2: BASELINE MODELING
# =================================================================
# Why: A Deep Learning model is only useful if it beats a simple linear model.
# We use Ridge Regression as our primary "Score to Beat".
print("\nPART 2: BASELINE ESTABLISHMENT (RIDGE REGRESSION)")

ridge = Ridge(alpha=1.0)
ridge.fit(X_train, y_train)
ridge_preds = ridge.predict(X_val)
ridge_rmse = np.sqrt(mean_squared_error(y_val, ridge_preds))

print(f"Baseline Ridge RMSE: {ridge_rmse:.6f}")

# =================================================================
# PART 3: DATA PREPROCESSING PIPELINE
# =================================================================
# Why: Neural networks require all inputs to be on the same scale (0 to 1 or -1 to 1).
# We use StandardScaler to normalize Pose, Gaze, and Action Unit values.
print("\nPART 3: DATA PREPROCESSING (SCALING)")

scaler = StandardScaler()
# Fit ONLY on train data to prevent data leakage (cheating)
X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)

# Verification: Show the scaled results
print(f"   Scaler applied: Training features now have Mean={X_train_scaled.mean():.2f} and Std={X_train_scaled.std():.2f}")
print(f"   (Ideal for Deep Learning: Mean=0, Std=1)")

# Convert NumPy arrays to PyTorch Tensors (The format required for MLPs)
X_train_torch = torch.FloatTensor(X_train_scaled)
y_train_torch = torch.FloatTensor(y_train).view(-1, 1) # Reshape for 1D output
X_val_torch = torch.FloatTensor(X_val_scaled)
y_val_torch = torch.FloatTensor(y_val).view(-1, 1)

# Create DataLoaders to feed data in small batches (32 rows at a time)
train_loader = DataLoader(TensorDataset(X_train_torch, y_train_torch), batch_size=32, shuffle=True)
val_loader = DataLoader(TensorDataset(X_val_torch, y_val_torch), batch_size=32, shuffle=False)

# =================================================================
# PART 4: NEURAL NETWORK (MLP) IMPLEMENTATION
# =================================================================
# This is the "Main Brain" of the project.
print("\nPART 4: NEURAL NETWORK (MLP) ARCHITECTURE")

class ValenceMLP(nn.Module):
    def __init__(self, input_dim):
        super(ValenceMLP, self).__init__()
        # Architecture: 256 -> 128 -> 64 -> 32 (A funnel design to extract features)
        self.model = nn.Sequential(
            nn.Linear(input_dim, 256), # Layer 1: Learn basic facial correlations
            nn.ReLU(),                 # Activation: Non-linearity (Solve complex patterns)
            nn.Dropout(0.3),           # Dropout: Forget 30% of data to prevent memorization
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1)           # Output: Final predicted valence score
        )
        
    def forward(self, x):
        return self.model(x)

# Initialize the model, optimizer (Adam), and loss function (MSE)
model = ValenceMLP(X_train_scaled.shape[1])

# Verification: Show the detailed architecture layers
print(f"   Model Initialized with {X_train_scaled.shape[1]} input features.")
print(f"   Layers: Input(422) -> Dense(256) -> Dense(128) -> Dense(64) -> Dense(32) -> Output(1)")
print(f"   Using ReLU Activation and Dropout (0.3) for regularization.")

optimizer = optim.Adam(model.parameters(), lr=0.001)
criterion = nn.MSELoss() # Standard error metric for regression

# =================================================================
# PART 5: TRAINING AND EVALUATION
# =================================================================
print("\nPART 5: MODEL TRAINING & OPTIMIZATION")

# Storage for plotting (equivalent to Keras "history")
history_loss = []
history_val_loss = []

# Training loop
for epoch in range(30): # 30 epochs for demonstrating convergence
    model.train()
    running_loss = 0.0
    for batch_X, batch_y in train_loader:
        optimizer.zero_grad()      # Reset math gradients
        outputs = model(batch_X)   # Perform Prediction
        loss = criterion(outputs, batch_y)
        loss.backward()            # Backpropagation (Calculate Error)
        optimizer.step()           # Update Neural Weights
        running_loss += loss.item()
    
    # Store average training loss for this epoch
    history_loss.append(running_loss / len(train_loader))
    
    # Calculate Validation loss for plotting
    model.eval()
    val_loss = 0.0
    with torch.no_grad():
        for b_X, b_y in val_loader:
            v_outputs = model(b_X)
            v_loss = criterion(v_outputs, b_y)
            val_loss += v_loss.item()
    history_val_loss.append(val_loss / len(val_loader))

    # Progress check every 10 epochs
    if (epoch + 1) % 10 == 0:
        print(f"Epoch {epoch+1}/30 processed.")

# Final evaluation on the Validation set
model.eval()
with torch.no_grad():
    final_preds = model(X_val_torch).numpy()
    final_rmse = np.sqrt(mean_squared_error(y_val, final_preds))

print(f"\nFinal Neural Network RMSE: {final_rmse:.6f}")
improvement = ((ridge_rmse - final_rmse) / ridge_rmse) * 100
print(f"Overall Improvement over Ridge Baseline: {improvement:.2f}%")

print("\nPROJECT PIPELINE COMPLETED SUCCESSFULLY.")

# --- Visualizing the Training Process ---
plt.figure(figsize=(10, 6))
plt.plot(history_loss, label='Training Loss', linewidth=2)
plt.plot(history_val_loss, label='Validation Loss', linewidth=2)
plt.xlabel('Epoch', fontsize=12)
plt.ylabel('Loss (MSE)', fontsize=12)
plt.title('Neural Network Training History - Loss', fontsize=14, fontweight='bold')
plt.legend(fontsize=11)
plt.grid(True, alpha=0.3)
plt.savefig('training_history.png', dpi=300, bbox_inches='tight')
print("\nSaved 'training_history.png'")

# FINAL SUMMARY
print("\n--- PROJECT FINAL SUMMARY ---")
print(f"1. Data loaded successfully ({X_train.shape[0]} training samples).")
print(f"2. Baseline Ridge RMSE: {ridge_rmse:.6f}")
print(f"3. Neural Network RMSE: {final_rmse:.6f}")
print(f"4. Improvement: {improvement:.2f}%")
print(f"5. Final model weights optimized and visuals saved.")

print("\nEND OF ANALYSIS")
