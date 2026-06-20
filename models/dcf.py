import numpy as np


def run_dcf_monte_carlo(
    free_cash_flow: float,
    growth_rate: float,
    terminal_growth_rate: float,
    discount_rate: float,
    shares_outstanding: float,
    projection_years: int = 10,
    n_simulations: int = 10_000,
    growth_std: float = 0.05,
    discount_std: float = 0.01,
) -> dict:
    """
    DCF valuation with Monte Carlo: randomises growth rate and WACC each run
    to produce a distribution of intrinsic values per share.
    """
    rng = np.random.default_rng(42)
    intrinsic_values = []

    for _ in range(n_simulations):
        g = float(np.clip(rng.normal(growth_rate, growth_std), -0.50, 1.00))
        r = float(np.clip(rng.normal(discount_rate, discount_std), 0.03, 0.40))
        tg = terminal_growth_rate

        fcf = free_cash_flow
        total_pv = 0.0

        for year in range(1, projection_years + 1):
            year_g = float(np.clip(rng.normal(g, growth_std * 0.4), -0.50, 1.00))
            fcf *= 1 + year_g
            total_pv += fcf / ((1 + r) ** year)

        # Terminal value (Gordon Growth Model) — guard against r <= tg
        if r > tg:
            terminal_pv = (fcf * (1 + tg) / (r - tg)) / ((1 + r) ** projection_years)
        else:
            terminal_pv = (fcf * 15) / ((1 + r) ** projection_years)

        iv_per_share = (total_pv + terminal_pv) / shares_outstanding
        intrinsic_values.append(iv_per_share)

    arr = np.array(intrinsic_values)
    # Clip extreme outliers for reporting
    lo, hi = np.percentile(arr, 1), np.percentile(arr, 99)
    arr_clipped = arr[(arr >= lo) & (arr <= hi)]

    return {
        "mean": float(np.mean(arr_clipped)),
        "median": float(np.median(arr_clipped)),
        "std": float(np.std(arr_clipped)),
        "p5": float(np.percentile(arr_clipped, 5)),
        "p10": float(np.percentile(arr_clipped, 10)),
        "p25": float(np.percentile(arr_clipped, 25)),
        "p75": float(np.percentile(arr_clipped, 75)),
        "p90": float(np.percentile(arr_clipped, 90)),
        "p95": float(np.percentile(arr_clipped, 95)),
        "distribution": arr_clipped,
    }
