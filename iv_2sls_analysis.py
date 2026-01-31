
"""
Advanced Causal Inference with Synthetic Instrumental Variables (2SLS)

This script:
1. Generates synthetic data with endogeneity
2. Estimates causal effect using OLS (biased)
3. Implements 2SLS from scratch using NumPy
4. Performs first-stage diagnostic (F-statistic, partial R²)
"""

import numpy as np

np.random.seed(42)
N = 5000

# -------- Data Generating Process --------
Z = np.random.normal(0, 1, N)        # Confounder
I = np.random.normal(0, 1, N)        # Instrument
u = np.random.normal(0, 1, N)

D = 0.8 * I + 0.6 * Z + u             # Endogenous treatment
TRUE_EFFECT = 2.5
Y = TRUE_EFFECT * D + 0.7 * Z + u     # Outcome

# -------- OLS --------
X_ols = np.column_stack((np.ones(N), D, Z))
beta_ols = np.linalg.inv(X_ols.T @ X_ols) @ X_ols.T @ Y
ols_effect = beta_ols[1]

# -------- First Stage (Instrument Relevance) --------
X_fs = np.column_stack((np.ones(N), I, Z))
beta_fs = np.linalg.inv(X_fs.T @ X_fs) @ X_fs.T @ D
D_hat = X_fs @ beta_fs

# First-stage diagnostics
resid_fs = D - D_hat
ssr = np.sum(resid_fs ** 2)
sst = np.sum((D - D.mean()) ** 2)
r_squared = 1 - ssr / sst

k = 1  # number of instruments
f_stat = (r_squared / k) / ((1 - r_squared) / (N - k - 1))

# -------- Second Stage --------
X_ss = np.column_stack((np.ones(N), D_hat, Z))
beta_2sls = np.linalg.inv(X_ss.T @ X_ss) @ X_ss.T @ Y
iv_effect = beta_2sls[1]

# -------- Bias & Percentage Difference --------
bias_ols = ols_effect - TRUE_EFFECT
percent_diff = ((ols_effect - iv_effect) / iv_effect) * 100

# -------- Results --------
print("True Causal Effect:", TRUE_EFFECT)
print("OLS Estimate:", ols_effect)
print("2SLS Estimate:", iv_effect)
print("OLS Bias:", bias_ols)
print("Percentage Difference (OLS vs 2SLS):", percent_diff, "%")
print("First Stage R-squared:", r_squared)
print("First Stage F-statistic:", f_stat)
