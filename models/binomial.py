import numpy as np
from scipy.stats import binom as binom_dist


def binomial_price_tree(
    current_price: float,
    annual_volatility: float,
    risk_free_rate: float,
    steps: int = 52,
    time_horizon: float = 1.0,
) -> dict:
    """
    Cox-Ross-Rubinstein (CRR) binomial tree.

    At each step the stock can move up by factor u or down by d = 1/u.
    p  = risk-neutral up-probability
    1-p = risk-neutral down-probability

    Terminal price with k up-moves: S0 * u^k * d^(steps-k)
    """
    dt = time_horizon / steps

    u = float(np.exp(annual_volatility * np.sqrt(dt)))
    d = 1.0 / u
    discount = float(np.exp(risk_free_rate * dt))

    p = float(np.clip((discount - d) / (u - d), 0.0, 1.0))
    q = 1.0 - p

    # Terminal prices and risk-neutral probabilities
    k_values = np.arange(steps + 1)  # 0..steps up-moves
    final_prices = current_price * (u ** k_values) * (d ** (steps - k_values))
    final_probs = np.array([float(binom_dist.pmf(k, steps, p)) for k in k_values])

    expected_final = float(np.dot(final_prices, final_probs))
    prob_above = float(np.sum(final_probs[final_prices > current_price]))

    # Expected price at each time step (using binomial mean)
    expected_prices = []
    for i in range(steps + 1):
        ki = np.arange(i + 1)
        step_prices = current_price * (u ** ki) * (d ** (i - ki))
        step_probs = np.array([float(binom_dist.pmf(k, i, p)) for k in ki])
        expected_prices.append(float(np.dot(step_prices, step_probs)))

    return {
        "up_factor": u,
        "down_factor": d,
        "risk_neutral_prob": p,
        "steps": steps,
        "dt": dt,
        "final_prices": final_prices.tolist(),
        "final_probs": final_probs.tolist(),
        "expected_final": expected_final,
        "min_final": float(final_prices.min()),
        "max_final": float(final_prices.max()),
        "prob_above": prob_above,
        "expected_prices": expected_prices,
    }
