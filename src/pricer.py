import numpy as np
from src.diffusion import simulate_gbm
from src.payoffs import autocall_athena_pv

def price_autocall(S0, r, q, sigma, T, n_steps, obs_indices, B_call, B_put, coupon, n_paths=100_000, seed=42,k_offset=0,S0_init=None):
    dt=T/n_steps
    N=n_paths
    paths = simulate_gbm(S0, r, q, sigma, T, n_steps, n_paths, seed=seed)
    pv=autocall_athena_pv(paths,dt,obs_indices,S0,r,B_call,B_put,coupon,k_offset=k_offset,S0_init=S0_init)
    price=np.mean(pv)
    std_err=np.std(pv,ddof=1)/np.sqrt(N)
    ci_low=price-1.96*std_err
    ci_high=price+1.96*std_err
    return {
    "price": float(price),
    "std_err": float(std_err),
    "ci_low": float(ci_low),
    "ci_high": float(ci_high),
    }
    

def compute_greeks(S0, r, q, sigma, T, n_steps, obs_indices, B_call, B_put, coupon, n_paths=100_000, seed=42):
    h_S = 0.01 * S0
    h_vol = 0.01

    V0= price_autocall(S0, r, q, sigma, T, n_steps, obs_indices, B_call, B_put, coupon, n_paths, seed)["price"]
    V_up_S = price_autocall(S0 + h_S, r, q, sigma, T, n_steps, obs_indices, B_call, B_put, coupon, n_paths=n_paths, seed=seed, S0_init=S0)["price"]
    V_down_S = price_autocall(S0 - h_S, r, q, sigma, T, n_steps, obs_indices, B_call, B_put, coupon, n_paths=n_paths, seed=seed, S0_init=S0)["price"]

    V_up_vol = price_autocall(S0, r, q, sigma + h_vol, T, n_steps, obs_indices, B_call, B_put, coupon, n_paths, seed)["price"]
    V_down_vol = price_autocall(S0, r, q, sigma - h_vol, T, n_steps, obs_indices, B_call, B_put, coupon, n_paths, seed)["price"]

    delta=(V_up_S-V_down_S)/(2*h_S)
    gamma=(V_up_S-2*V0+V_down_S)/(h_S**2)
    vega=(V_up_vol-V_down_vol)/(2*h_vol)
    return {
        "delta": float(delta),
        "gamma": float(gamma),
        "vega": float(vega),
        }