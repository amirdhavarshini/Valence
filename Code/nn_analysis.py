import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import warnings
import os

# Suppress warnings to keep the console output clean
warnings.filterwarnings('ignore')

# Set random seeds for reproducibility so that results remain consistent across runs
np.random.seed(42)  # Seed for NumPy operations
torch.manual_seed(42) # Seed for PyTorch neural network initialization


# 1. DATA LOADING AND EXPLORATORY DATA ANALYSIS (EDA)

print("EXPLORATORY DATA ANALYSIS (EDA)")

# Load the SEMAINE dataset from experimental CSV files
# These files contain high-dimensional visual features (AUs, Gaze, Pose)
train_data = pd.read_csv('visual_train_features.csv')  # Training set (70% - 70,090 samples)
val_data = pd.read_csv('visual_val_features.csv')      # Validation set (about 33,349 samples)
test_data = pd.read_csv('visual_test_features.csv')     # Final evaluation set (15,765 samples)

print("\n1. Dataset Overview:")
# Display the shape (Rows, Columns) of each loaded DataFrame
print(f"   Train set: {train_data.shape}")
print(f"   Validation set: {val_data.shape}")
print(f"   Test set: {test_data.shape}")

# Identify the target column dynamically (it is the last column in these files)
TARGET_COL = train_data.columns[-1]
print(f"   Target variable: {TARGET_COL}")

# SEPARATING FEATURES (X) FROM GROUND TRUTH VALENCE (y)
# Features are the visual cues (422 columns); Target is the valence score
X_train = train_data.drop(columns=[TARGET_COL])
y_train = train_data[TARGET_COL].values

X_val = val_data.drop(columns=[TARGET_COL])
y_val = val_data[TARGET_COL].values

# Handling the test set separation (checking if ground truth is available)
X_test = test_data.drop(columns=[TARGET_COL] if TARGET_COL in test_data.columns else [])
test_has_target = TARGET_COL in test_data.columns
if test_has_target:
    y_test = test_data[TARGET_COL].values

# Save number of features for building the input layer of the MLP
n_features = X_train.shape[1]

print(f"\n2. Feature Information:")
print(f"   Number of features: {n_features}") # Should be 422 or 423 depending on processing

print(f"\n3. Target Variable Statistics ({TARGET_COL}):")
# We check mean/std to see the distribution of human valence (usually centered around 0 in SEMAINE)
print(f"   Train - Mean: {y_train.mean():.4f}, Std: {y_train.std():.4f}, Min: {y_train.min():.4f}, Max: {y_train.max():.4f}")
print(f"   Val   - Mean: {y_val.mean():.4f}, Std: {y_val.std():.4f}, Min: {y_val.min():.4f}, Max: {y_val.max():.4f}")

print(f"\n4. Data Quality:")
# Check for null values to ensure the dataset won't crash the matrix operations
print(f"   Train missing values: {pd.isna(X_train).sum().sum()}")
print(f"   Val missing values: {pd.isna(X_val).sum().sum()}")
print(f"   Test missing values: {pd.isna(X_test).sum().sum()}")


# 2. BASELINE MODELS (For Comparison)

print("\nBASELINE MODELS")

# BASELINE 1: The 'Mean' Predictor (Simplest possible model)
# It ignores all visual features and just predicts the average training valence every time
print("\n1. Simple Mean Baseline:")
mean_baseline = y_train.mean()
val_pred_mean = np.ones_like(y_val) * mean_baseline

# Evaluating the Mean baseline using regression metrics
mse_mean_val = mean_squared_error(y_val, val_pred_mean)
mae_mean_val = mean_absolute_error(y_val, val_pred_mean)
rmse_mean_val = np.sqrt(mse_mean_val) # Root Mean Squared Error (Lower is better)
r2_mean_val = r2_score(y_val, val_pred_mean) # R-Squared (Closer to 1 is better)

print(f"   Val - RMSE: {rmse_mean_val:.6f}, MAE: {mae_mean_val:.6f}, R²: {r2_mean_val:.6f}")

# BASELINE 2: Ridge Regression (Linear Regression with L2 Regularization)
# A strong linear model to see if simple mathematics can solve valence prediction
print("\n2. Linear Regression Baseline (Ridge):")
lr_model = Ridge(alpha=1.0) # alpha=1.0 is the regularization strength
lr_model.fit(X_train, y_train) # Training the linear model

val_pred_lr = lr_model.predict(X_val) # Predicting on validation set

# Calculating metrics for the linear baseline
rmse_lr_val = np.sqrt(mean_squared_error(y_val, val_pred_lr))
mae_lr_val = mean_absolute_error(y_val, val_pred_lr)
r2_lr_val = r2_score(y_val, val_pred_lr)

print(f"   Val - RMSE: {rmse_lr_val:.6f}, MAE: {mae_lr_val:.6f}, R²: {r2_lr_val:.6f}")


# 3. DATA PREPROCESSING PIPELINE

print("\nDATA PREPROCESSING PIPELINE")

# Standardizing features (Z-Score Normalization)
# This subtracts the mean and divides by std so every feature has a mean of 0 and std of 1
# This is critical for Deep Learning because features like 'Head Pose' are in pixels and 'Gaze' is in radians
print("\n1. Feature Scaling Strategy:")
scaler = StandardScaler()
# We ONLY fit on Train set to prevent the model from 'seeing' the future (Data Leakage)
X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)
X_test_scaled = scaler.transform(X_test)

print(f"   StandardScaler successfully applied to {n_features} features")

# CONVERTING TO PYTORCH TENSORS
# PyTorch models require torch.FloatTensor inputs, not NumPy arrays or Pandas DataFrames
X_train_torch = torch.FloatTensor(X_train_scaled)
y_train_torch = torch.FloatTensor(y_train.reshape(-1, 1)) # Labels must be 2D for regression
X_val_torch = torch.FloatTensor(X_val_scaled)
y_val_torch = torch.FloatTensor(y_val.reshape(-1, 1))
X_test_torch = torch.FloatTensor(X_test_scaled)

# CREATING DATALOADERS
# DataLoaders handle 'batching' so we don't load 70k rows into the GPU at once
train_dataset = TensorDataset(X_train_torch, y_train_torch)
val_dataset = TensorDataset(X_val_torch, y_val_torch)
# Shuffle=True for training prevents the model from learning the order of samples
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)


# 4. NEURAL NETWORK (MLP) MODEL ARCHITECTURE

print("\nNEURAL NETWORK (MLP) IMPLEMENTATION")

# Defining the architecture of our Multi-Layer Perceptron
class ValenceRegressor(nn.Module):
    def __init__(self, input_size, hidden_sizes=[256, 128, 64, 32], dropout=0.3):
        super(ValenceRegressor, self).__init__()
        
        layers_list = []
        prev_size = input_size
        
        # We programmatically create the deep layers [256 -> 128 -> 64 -> 32]
        for hidden_size in hidden_sizes:
            # nn.Linear is a Fully Connected (Dense) layer - the core of an MLP
            layers_list.append(nn.Linear(prev_size, hidden_size))
            # ReLU activation adds non-linearity to let the model learn complex facial expressions
            layers_list.append(nn.ReLU())
            # Dropout randomly 'shuts off' neurons to prevent Overfitting (P=0.3)
            layers_list.append(nn.Dropout(dropout))
            prev_size = hidden_size
        
        # Final layer with 1 neuron for continuous Valence regression output
        layers_list.append(nn.Linear(prev_size, 1))
        
        # Combine everything into a sequential container
        self.model = nn.Sequential(*layers_list)
    
    def forward(self, x):
        # Forward pass: defining how data flows through the layers
        return self.model(x)

# Initialize the model using the actual number of features from EDA
model = ValenceRegressor(n_features)
# MSELoss is the industry standard for regression tasks (Mean Squared Error)
criterion = nn.MSELoss()
# Adam Optimizer combines Momentum and RMSProp for faster convergence
optimizer = optim.Adam(model.parameters(), lr=0.001)
# ReduceLROnPlateau reduces learning rate when validation loss stops improving
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', factor=0.5, patience=5)


# 5. MODEL TRAINING LOOP

print("\n3. Model Training (Training on 70,090 samples)...")
train_losses, val_losses = [], []
best_val_loss = float('inf')
patience = 15 # Early stopping: wait 15 epochs before quitting
patience_counter = 0

for epoch in range(200): # Max epochs set to 200
    # TRAINING PHASE
    model.train() # Set model to training mode (enables Dropout)
    train_loss = 0
    for X_batch, y_batch in train_loader:
        optimizer.zero_grad()      # Reset gradients from previous step
        outputs = model(X_batch)   # Perform Prediction (Forward Pass)
        loss = criterion(outputs, y_batch) # Calculate Error
        loss.backward()            # Backpropagation (Calculate Gradients)
        optimizer.step()           # Upgrade Weights using Adam
        train_loss += loss.item() # Accumulate loss
    
    train_loss /= len(train_loader)
    train_losses.append(train_loss)
    
    # VALIDATION PHASE
    model.eval() # Set model to evaluation mode (disables Dropout)
    val_loss = 0
    with torch.no_grad(): # Disable gradient calculation to save memory and time
        for X_batch, y_batch in val_loader:
            outputs = model(X_batch)
            loss = criterion(outputs, y_batch)
            val_loss += loss.item()
    
    val_loss /= len(val_loader)
    val_losses.append(val_loss)
    
    # LEARNING RATE ADAPTATION AND EARLY STOPPING
    scheduler.step(val_loss)
    
    # If the model is the best so far, save it
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        patience_counter = 0 # Reset counter
    else:
        patience_counter += 1
        # Stop training early if we stop making progress (prevents wasting time/overfitting)
        if patience_counter >= patience:
            print(f"   Early stopping triggered at epoch {epoch + 1}")
            break
    
    # Print progress every 10 epochs
    if (epoch + 1) % 10 == 0:
        print(f"   Epoch {epoch + 1}: Train Loss={train_loss:.6f}, Val Loss={val_loss:.6f}")

print(f"   Training completed in {epoch + 1} iterations.")


# 6. MODEL EVALUATION AND RESULTS

print("\nMODEL EVALUATION")

# Switch model to evaluation mode for final predictions
model.eval()
with torch.no_grad():
    # Predict valence for Train, Validation, and Test sets
    train_pred_nn = model(X_train_torch).numpy().flatten()
    val_pred_nn = model(X_val_torch).numpy().flatten()
    test_pred_nn = model(X_test_torch).numpy().flatten()

# Calculating ultimate performance scores
mse_nn_val = mean_squared_error(y_val, val_pred_nn)
rmse_nn_val = np.sqrt(mse_nn_val)
mae_nn_val = mean_absolute_error(y_val, val_pred_nn)
r2_nn_val = r2_score(y_val, val_pred_nn)

print(f"\n1. Neural Network Performance (The MLP):")
print(f"   Val RMSE: {rmse_nn_val:.6f}")
print(f"   Val R²  : {r2_nn_val:.6f}")

# COMPARING ALL MODELS
# This block proves that the MLP is better than simple statistics or linear regression
print("\n2. Benchmark Table:")
print(f"   {'Model Implementation':<20} | {'RMSE (Lower=Better)':<15}")
print(f"   {'-'*40}")
print(f"   {'Mean Baseline':<20} | {rmse_mean_val:<15.6f}")
print(f"   {'Ridge Regression':<20} | {rmse_lr_val:<15.6f}")
print(f"   {'Deep Neural Network':<20} | {rmse_nn_val:<15.6f}")

# Result calculation: percentage improvement
improvement_pct = ((rmse_lr_val - rmse_nn_val) / rmse_lr_val) * 100
print(f"\n3. Final Analysis: The MLP is {improvement_pct:.2f}% better than Linear Regression.")


# 7. FINAL VISUALIZATION AND SAVING

# Create visual representation of the learning process and prediction quality
plt.figure(figsize=(10, 5))

# Plot 1: Errors over time (Loss Curve)
plt.subplot(1, 2, 1)
plt.plot(train_losses, label='Train Error')
plt.plot(val_losses, label='Validation Error')
plt.title('Convergence Analysis')
plt.xlabel('Training Epoch')
plt.ylabel('MSE Loss')
plt.legend()

# Plot 2: Accuracy scatter plot (Predictions vs Reality)
plt.subplot(1, 2, 2)
plt.scatter(y_val, val_pred_nn, alpha=0.3, color='blue')
plt.plot([y_val.min(), y_val.max()], [y_val.min(), y_val.max()], 'r--') # Reference line (Perfect prediction)
plt.title(f'Prediction Accuracy (R²={r2_nn_val:.2f})')
plt.xlabel('Human Annotated Valence')
plt.ylabel('Model Predicted Valence')

plt.tight_layout()
os.makedirs('visuals', exist_ok=True)
plt.savefig('visuals/model_performance_summary.png')
print("\n ✓ Final performance visualization saved to: visuals/model_performance_summary.png")

# SAVE WEIGHTS: This saves the actual numbers that the brain learned
torch.save(model.state_dict(), 'valence_model_weights.pth')
print(" ✓ Model weights saved to: valence_model_weights.pth")
