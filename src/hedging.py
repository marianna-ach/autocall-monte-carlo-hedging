import numpy as np
from src.pricer import price_autocall
from src.diffusion import simulate_gbm

def delta_at_t(S_curr, S0, step_idx, dt, r, q, sigma, n_steps, obs_indices, B_call, B_put, coupon, n_mc=5_000, seed=42):
    rem_steps = n_steps - step_idx
    rem_T = rem_steps * dt
    rem_obs = [idx - step_idx for idx in obs_indices if idx > step_idx]
    k_offset = len(obs_indices) - len(rem_obs)

    h_S = 0.01 * S_curr
    V_up = price_autocall(S_curr + h_S, r, q, sigma, rem_T, rem_steps, rem_obs, B_call, B_put, coupon, n_paths=n_mc, seed=seed, k_offset=k_offset,S0_init=S0)["price"]
    V_down = price_autocall(S_curr - h_S, r, q, sigma, rem_T, rem_steps, rem_obs, B_call, B_put, coupon, n_paths=n_mc, seed=seed, k_offset=k_offset,S0_init=S0)["price"]

    return (V_up - V_down) / (2 * h_S)

def simulate_delta_hedging(S0, r, q, sigma, T, n_steps, obs_indices, B_call, B_put, coupon, rebal_freq=5, n_sim=200, n_mc=5_000, seed=42):
    paths = simulate_gbm(S0, r, q, sigma, T, n_steps, n_sim, seed=seed)
    dt = T / n_steps
    pnls = []
    delta_0 = delta_at_t(S0, S0, 0, dt, r, q, sigma, n_steps, obs_indices, B_call, B_put, coupon, n_mc, seed)
    V0 = price_autocall(S0, r, q, sigma, T, n_steps, obs_indices, B_call, B_put, coupon, seed=seed, k_offset=0, S0_init=None)["price"]

    for i in range(0, n_sim):
        delta = delta_0
        cash = V0 - delta * S0
        called = False
        pnl = 0.0
        for step in range(1, n_steps + 1):
            S_curr = paths[i, step]
            cash = cash * np.exp(r * dt) + delta * paths[i, step - 1] * (np.exp(q * dt) - 1)

            if step in obs_indices:
                k = obs_indices.index(step) + 1
                if S_curr >= B_call:
                    port_val = delta * S_curr + cash
                    payoff = 100 + k * coupon
                    pnl = port_val - payoff
                    called = True
                    break
                if step == obs_indices[-1] and called == False:
                    port_val = delta * S_curr + cash
                    if S_curr >= B_put:
                        payoff = 100
                    else:
                        payoff = 100 * S_curr / S0
                    pnl = port_val - payoff
                    break
            if step % rebal_freq == 0 and step < n_steps:
                new_delta = delta_at_t(S_curr, S0, step, dt, r, q, sigma, n_steps, obs_indices, B_call, B_put, coupon, n_mc, seed)
                cash = cash - (new_delta - delta) * S_curr
                delta = new_delta

        pnls.append(pnl)

    pnls = np.array(pnls)
    mean_pnl = np.mean(pnls)
    std_pnl = np.std(pnls, ddof=1)
    rmse = np.sqrt(np.mean(pnls ** 2))

    return {
        "pnls": pnls,
        "mean_pnl": float(mean_pnl),
        "std_pnl": float(std_pnl),
        "rmse": float(rmse),
    }