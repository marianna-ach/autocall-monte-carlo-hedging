import numpy as np

def simulate_gbm(S0, r, q, sigma, T, n_steps, n_paths, antithetic=True, seed=42):
    rng=np.random.default_rng(seed)
    dt = T / n_steps

    if antithetic==True:
        if n_paths%2!=0:
            raise ValueError("n_paths must be even when antithetic=True")
        Z=rng.standard_normal((n_paths // 2, n_steps))
        Z= np.vstack([Z, -Z])
    else:
         Z = rng.standard_normal((n_paths, n_steps))
    log_returns = (r - q - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * Z
    cum_log_returns=np.cumsum(log_returns, axis=1)
    paths=np.column_stack([np.full(n_paths, S0), S0 * np.exp(cum_log_returns)])
    return paths