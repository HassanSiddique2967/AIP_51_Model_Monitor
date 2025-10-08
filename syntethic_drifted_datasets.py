import pandas as pd
import numpy as np
import os

# -----------------------------
# Load test dataset
# -----------------------------
df = pd.read_csv("test_prepared.csv", header=None)

print("Original test dataset shape:", df.shape)

# Separate target and features
y = df.iloc[:, 0]        # target column
X = df.iloc[:, 1:]       # feature columns

# Sample ~200 rows to make files small & manageable
X_sample = X.sample(n=200, random_state=42).reset_index(drop=True)
y_sample = y.loc[X_sample.index].reset_index(drop=True)

# -----------------------------
# Drifted datasets
# -----------------------------

# 1. Shift Feature 0 (+2.0)
drift1 = X_sample.copy()
drift1.iloc[:, 0] = drift1.iloc[:, 0] + 2.0

# 2. Increase variance Feature 2 (*3)
drift2 = X_sample.copy()
drift2.iloc[:, 2] = drift2.iloc[:, 2] * 3.0

# 3. Category Shift Feature 3 → force all = 6
drift3 = X_sample.copy()
drift3.iloc[:, 3] = 6

# 4. Category Collapse Feature 5 → force all = 0
drift4 = X_sample.copy()
drift4.iloc[:, 5] = 0

# 5. Outliers in Feature 6 → replace 10% with 50
drift5 = X_sample.copy()
outlier_indices = np.random.choice(drift5.index, size=int(0.1 * len(drift5)), replace=False)
drift5.loc[outlier_indices, drift5.columns[6]] = 50

# 6. Random Noise to All Features (Gaussian N(0,2))
drift6 = X_sample.copy()
drift6 = drift6 + np.random.normal(0, 2, drift6.shape)

# -----------------------------
# Save all drifted datasets
# -----------------------------

os.makedirs("drifted_datasets", exist_ok=True)

def save_drifted(name, X_mod):
    df_out = pd.concat([y_sample, X_mod], axis=1)
    df_out.to_csv(f"drifted_datasets/{name}", index=False, header=False)
    print(f"Saved: {name} with shape {df_out.shape}")

save_drifted("drift_feature0_shift.csv", drift1)
save_drifted("drift_feature2_variance.csv", drift2)
save_drifted("drift_feature3_category.csv", drift3)
save_drifted("drift_feature5_collapse.csv", drift4)
save_drifted("drift_feature6_outliers.csv", drift5)
save_drifted("drift_allfeatures_noise.csv", drift6)
