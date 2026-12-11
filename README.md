# Athena Autocallable Note — Monte Carlo Pricing, Greeks & Dynamic Delta-Hedging Engine

A vectorized Python quantitative finance engine to price **Athena Autocallable structured notes**, compute pathwise sensitivities (Delta, Gamma, Vega) via variance-reduced Monte Carlo, and simulate **dynamic Delta-hedging replication P&L** across rebalancing frequencies.

---

## 1. Product Specification & Payoff Mechanics

We consider a 2-year quarterly **Athena Autocallable Note** ($N = 100\%$) on an underlying equity/index $S_t$ observed at discrete dates $0 < t_1 < t_2 < \dots < t_M = T$:

* **Early Redemption (Autocall) at $t_k$ ($k < M$):** If $S_{t_k} \ge B_{\text{call}}$, the note is called early and pays:
  $$\text{Payoff}(t_k) = 100 + k \cdot c$$
* **Maturity Payoff at $t_M = T$ (if never called):**
  * **Coupon Redemption:** If $S_T \ge B_{\text{call}}$, pays $100 + M \cdot c$.
  * **Conditional Capital Protection:** If $B_{\text{put}} \le S_T < B_{\text{call}}$, pays $100$.
  * **Downside Knock-In Exposure (European Barrier):** If $S_T < B_{\text{put}}$, the investor suffers a 1-for-1 capital loss from initial strike $S_0$:
    $$\text{Payoff}(T) = 100 \cdot \frac{S_T}{S_0}$$

From a structuring standpoint, the investor is **short a Down-and-In Put** (strike $S_0$, European barrier $B_{\text{put}}$) to finance a strip of **digital / step-up autocallable coupons** — resulting in a **Short Gamma** and **Short Vega** book for the issuing desk.

---

## 2. Numerical Methodology & Architecture

```text
autocall-monte-carlo-hedging/
├── src/
│   ├── diffusion.py       # Vectorized exact GBM simulation with Antithetic Variates
│   ├── payoffs.py         # Path-dependent Athena payoff with remaining coupon offset
│   ├── pricer.py          # Discounted expectation, 95% CI & CRN finite-difference Greeks
│   └── hedging.py         # Dynamic Delta-hedging P&L engine with dividend & cash carry
├── tests/
│   └── test_sanity.py     # Martingale test, Black-Scholes call benchmark & hedging check
├── figures/               # Generated pricing, Greeks & hedging P&L diagnostics
└── main.py                # End-to-end simulation & visualization script

```

### Key Quantitative Features
* **Exact Log-Normal Diffusion & Antithetic Variates:** Simulates $S_{t+\Delta t} = S_t \exp\left((r - q - \frac{1}{2}\sigma^2)\Delta t + \sigma\sqrt{\Delta t}\,Z\right)$ pairing $(Z, -Z)$ to halve Monte Carlo standard error.
* **Common Random Numbers (CRN) Greeks:** Central finite-difference bumps ($\pm 1\%$ spot, $\pm 1\%$ vol) reuse identical Brownian paths (`seed`) to eliminate Monte Carlo noise in Delta, Gamma, and Vega estimation.
* **Self-Financing Delta-Hedging Simulator:** Tracks cash account accrual at $e^{r\Delta t}$, continuous dividend yield carry $q$, discrete re-hedging via nested Monte Carlo `delta_at_t` (adjusting remaining coupon accrual `k_offset`), and terminal / early-call P&L upon barrier trigger.

---

## 3. Quantitative Results & Desk Analysis

**Benchmark Parameters:** $S_0 = 100$, $r = 3\%$, $q = 1\%$, $\sigma = 25\%$, $T = 2\text{Y}$ ($504$ trading days, quarterly observations every $63$ days), $B_{\text{call}} = 100$, $B_{\text{put}} = 60$, quarterly coupon $c = 2.5\%$.

| Metric | Value | Financial Interpretation |
| :--- | :---: | :--- |
| **Autocall Fair Value ($V_0$)** | `98.75%` ($\pm 0.08\%$) | Slight discount to par reflecting downside tail risk below $B_{\text{put}}=60$ |
| **Initial Delta ($\Delta_0$)** | `+0.293` | Net long equity exposure from the short Down-and-In Put |
| **Initial Gamma ($\Gamma_0$)** | `-0.020` | **Short Gamma**: trader loses on large spot swings around barriers |
| **Initial Vega ($\mathcal{V}_0$)** | `-35.22` | **Short Vega**: higher implied vol increases barrier breach probability |
| **Monthly Hedging P&L ($\mu \pm \sigma$)** | `1.17 ± 5.39` | Significant discrete rebalancing & digital jump dispersion |
| **Weekly Hedging P&L ($\mu \pm \sigma$)** | `0.54 ± 3.48` | Variance shrinks ($\propto \sqrt{\Delta t}$) toward theoretical replication |

### Spot Price & Delta Regimes
![Price and Delta Profile](figures/price_delta_profile.png)
* **Above $B_{\text{call}} = 100$:** High probability of early redemption caps upside value around $100 + c$; Delta compresses toward $0$, creating a pronounced **Short Gamma** pocket near the autocall barrier.
* **Near $B_{\text{put}} = 60$:** Potential loss of capital protection increases Delta sensitivity to downside moves.

### Dynamic Delta-Hedging Replication Error
![Hedging P&L Distribution](figures/hedging_pnl_dist.png)
* Increasing rebalancing frequency from monthly (`21d`) to weekly (`5d`) reduces P&L standard deviation from **5.39%** to **3.48%**.
* Residual tail dispersion stems from **digital discontinuity (pin risk)** near observation barriers $B_{\text{call}}$ and maturity barrier $B_{\text{put}}$, where Delta jumps abruptly and discrete hedging cannot fully replicate Gamma.

### Implied Volatility Sensitivity (Short Vega)
![Vega Profile](figures/vega_profile.png)
* Present value decreases monotonically with implied volatility $\sigma$: higher volatility increases the probability of breaching $B_{\text{put}} = 60$ at maturity without commensurate upside participation above $B_{\text{call}} = 100$.

---

## 4. Quickstart

    pip install -r requirements.txt
    python3 -m tests.test_sanity
    python3 main.py
