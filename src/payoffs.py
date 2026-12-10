import numpy as np

def autocall_athena_pv(paths, dt, obs_indices, S0, r, B_call, B_put, coupon,k_offset=0,S0_init=None):
    S0_ref = S0 if S0_init is None else S0_init
    n_paths = paths.shape[0]
    pv = np.zeros(n_paths)
    alive = np.ones(n_paths, dtype=bool)
    M = len(obs_indices)
    S_T = paths[:, obs_indices[-1]]
    T = obs_indices[-1] * dt

    for k, idx in enumerate(obs_indices[:-1], start=1):
        S_t = paths[:, idx]
        t_k = idx * dt
        called_now = alive & (S_t >= B_call)
        pv[called_now] = np.exp(-r * t_k) * (100 + (k + k_offset) * coupon)
        alive = alive & (~called_now)

    mat_call = alive & (S_T >= B_call)
    pv[mat_call] = np.exp(-r * T) * (100 + (M + k_offset) * coupon)
    mat_mid = alive & (S_T >= B_put) & (S_T < B_call)
    pv[mat_mid] = np.exp(-r * T) * 100
    mat_put = alive & (S_T < B_put)
    pv[mat_put] = np.exp(-r * T) * (100 * S_T[mat_put] / S0_ref)
    return pv