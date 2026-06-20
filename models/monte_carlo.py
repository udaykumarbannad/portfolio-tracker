import numpy as np


def simulate_price_paths(
    current_price: float,
    annual_return: float,
    annual_volatility: float,
    days: int = 252,
    n_simulations: int = 10_000,
    risk_free_rate: float = 0.04,
    use_risk_free: bool = False,
) -> dict:
    """
    Geometric Brownian Motion (GBM) Monte Carlo simulation.

    dS = mu*S*dt + sigma*S*dW
    => S(t+dt) = S(t) * exp((mu - 0.5*sigma^2)*dt + sigma*sqrt(dt)*Z)
    """
    rng = np.random.default_rng(seed=None)

    mu = risk_free_rate if use_risk_free else annual_return
    sigma = annual_volatility
    dt = 1 / 252

    # Shape: (n_simulations, days+1)
    prices = np.zeros((n_simulations, days + 1))
    prices[:, 0] = current_price

    Z = rng.standard_normal((n_simulations, days))
    log_returns = (mu - 0.5 * sigma ** 2) * dt + sigma * np.sqrt(dt) * Z
    prices[:, 1:] = current_price * np.exp(np.cumsum(log_returns, axis=1))

    final = prices[:, -1]

    return {
        "paths": prices,
        "final_prices": final,
        "mean_final": float(np.mean(final)),
        "median_final": float(np.median(final)),
        "std_final": float(np.std(final)),
        "p5": float(np.percentile(final, 5)),
        "p10": float(np.percentile(final, 10)),
        "p25": float(np.percentile(final, 25)),
        "p75": float(np.percentile(final, 75)),
        "p90": float(np.percentile(final, 90)),
        "p95": float(np.percentile(final, 95)),
        "prob_above_current": float(np.mean(final > current_price)),
        "prob_gain_10pct": float(np.mean(final > current_price * 1.10)),
        "prob_gain_20pct": float(np.mean(final > current_price * 1.20)),
        "prob_loss_10pct": float(np.mean(final < current_price * 0.90)),
        "prob_loss_20pct": float(np.mean(final < current_price * 0.80)),
    }
