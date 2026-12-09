from src.diffusion import simulate_gbm
import numpy as np
paths=(simulate_gbm(S0=100, r=0.03, q=0.01, sigma=0.20, T=1.0, n_steps=252, n_paths=100_000))

print(np.mean([paths[:,-1]]))
print(np.exp(-0.03 * 1.0) *(np.mean(np.maximum(paths[:, -1] - 100, 0))))
