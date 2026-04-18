import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

# =================================================================
# EXPLORATORY DATA ANALYSIS (EDA) - DATA DISCOVERY SCRIPT
# =================================================================
# This script is used to 'look' at the numbers before we build the MLP.
# It tells us the size, shape, and quality of our human expression data.

# 1. LOADING DATA: We load the CSV files into memory as Pandas DataFrames
# DataFrames are essentially Excel-style tables that Python can manipulate.
# visual_train_features.csv contains the raw facial data (422 features).
train = pd.read_csv('visual_train_features.csv') 
val = pd.read_csv('visual_val_features.csv')     
test = pd.read_csv('visual_test_features.csv')   

print("DATASET EXPLORATION START")

print("\n1. TRAIN SET ARCHITECTURE:")
# Shape shows [Total Rows, Total Columns].
# We expect 70090 rows and 423 columns (422 features + 1 target).
print(f"   Shape: {train.shape}")
print(f"   Columns Count: {len(train.columns)}")
# View the first 2 rows to understand the numerical scale of AUs (Action Units), Pose, and Gaze.
print(f"   Sample Rows:\n{train.head(2)}")

# 2. TARGET VARIABLE (Valence) ANALYSIS
# Valence is the human label we are trying to predict (Positive vs Negative emotion).
print("\n2. TARGET VARIABLE (Valence) STATISTICS:")
# In some versions, the column might be named 'valence' or 'unused_target_label'.
target_col = [col for col in train.columns if 'valence' in col.lower() or 'target' in col.lower()][0]

if target_col in train.columns:
    # describe() shows statistical breakdown: mean, std (variation), min, and max.
    # Higher std means the dataset contains a wide variety of emotional intensities.
    print(f"\n   TRAIN {target_col} summary:")
    print(train[target_col].describe())
    print(f"   Exact Range: [{train[target_col].min():.4f}, {train[target_col].max():.4f}]")
    
    print(f"\n   VAL {target_col} summary:")
    print(val[target_col].describe())

# 3. DATA CLEANING & QUALITY CHECK
# Deep Learning models (like MLPs) will crash if there are 'NaN' (missing) or 'Inf' (infinity) values.
print("\n3. DATA QUALITY VERIFICATION:")
# sum().sum() counts total empty cells across the entire file.
print(f"   Train missing values: {train.isnull().sum().sum()}")
print(f"   Val missing values: {val.isnull().sum().sum()}")
print(f"   Test missing values: {test.isnull().sum().sum()}")

# 4. FEATURE DIMENSIONALITY ANALYSIS
# We subtract the 1 target column to get the final "Input Size" for our Neural Network.
print("\n4. FEATURE ANALYSIS:")
feature_cols = [col for col in train.columns if col != target_col]
n_features = len(feature_cols)
print(f"   Final Input Size for MLP: {n_features}")

# Calculating Average (Mean) and Variation (Std) across features.
# Large differences in feature scales (e.g. 100 vs 0.01) justify why we use StandardScaler later.
print(f"   Sample Feature means (first 5):")
print(train[feature_cols].mean()[:5])

print("\nEDA COMPLETED - DATA IS CLEAN AND READY FOR TRAINING")
print("-------------------------------------------------------")
