"""Synthetic reconciliation events. Nothing here is customer or employer data."""

import numpy as np

FEATURES = ("amount_units", "account_age_days", "events_last_day", "quality_index")
BOUNDS = ((0, 1_000_000), (0, 36_500), (0, 10_000), (0, 1))
WINDOW = 256
SCENARIOS = {"stable": 201, "shifted": 202}


def events(n: int, seed: int, *, shifted: bool = False) -> np.ndarray:
    """Generate features only. Shifted inputs model a change in synthetic traffic mix."""
    rng = np.random.default_rng(seed)
    return np.column_stack((
        rng.lognormal(4.0 + (0.70 if shifted else 0.0), 0.65, n),
        rng.gamma(2.3, 220, n).astype(int),
        rng.poisson(3.2, n),
        rng.beta(3 if shifted else 7, 5 if shifted else 3, n),
    ))


def labeled_events(n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Create a noisy toy 'manual reconciliation needed' label, not a fraud label."""
    x = events(n, seed)
    rng = np.random.default_rng(seed + 10_000)
    amount, age, count, quality = x.T
    logit = (
        -4.3 + 1.20 * (np.log(amount) - 4.0)
        + 0.28 * (count - 3.2) - 0.0022 * (age - 480)
        + 4.3 * (0.7 - quality) + rng.normal(0, 0.5, n)
    )
    y = (rng.random(n) < (1 / (1 + np.exp(-logit)))).astype(int)
    return x, y


def demo_batch(scenario: str) -> np.ndarray:
    return events(WINDOW, SCENARIOS[scenario], shifted=scenario == "shifted")
