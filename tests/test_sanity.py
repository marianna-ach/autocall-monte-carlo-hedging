from src.diffusion import simulate_gbm
from src.pricer import price_autocall, compute_greeks
import numpy as np

paths = simulate_gbm(S0=100, r=0.03, q=0.01, sigma=0.20, T=1.0, n_steps=252, n_paths=100_000)

print("Martingale E[S_T]:", np.mean(paths[:, -1]))
print("Call BS:", np.exp(-0.03 * 1.0) * np.mean(np.maximum(paths[:, -1] - 100, 0)))

print("Autocall Price:", price_autocall(S0=100, r=0.03, q=0.01, sigma=0.25, T=2.0, n_steps=504, obs_indices=[63, 126, 189, 252, 315, 378, 441, 504], B_call=100, B_put=60, coupon=2.5))
print("Autocall Greeks:", compute_greeks(S0=100, r=0.03, q=0.01, sigma=0.25, T=2.0, n_steps=504, obs_indices=[63, 126, 189, 252, 315, 378, 441, 504], B_call=100, B_put=60, coupon=2.5))

from src.hedging import simulate_delta_hedging

res_monthly = simulate_delta_hedging(S0=100, r=0.03, q=0.01, sigma=0.25, T=2.0, n_steps=504, obs_indices=[63, 126, 189, 252, 315, 378, 441, 504], B_call=100, B_put=60, coupon=2.5, rebal_freq=21, n_sim=100, n_mc=3_000)
res_weekly = simulate_delta_hedging(S0=100, r=0.03, q=0.01, sigma=0.25, T=2.0, n_steps=504, obs_indices=[63, 126, 189, 252, 315, 378, 441, 504], B_call=100, B_put=60, coupon=2.5, rebal_freq=5, n_sim=100, n_mc=3_000)

print("Hedging Mensuel (std_pnl):", res_monthly["std_pnl"], "Mean:", res_monthly["mean_pnl"])
print("Hedging Hebdo   (std_pnl):", res_weekly["std_pnl"], "Mean:", res_weekly["mean_pnl"])