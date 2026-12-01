from pathlib import Path

import numpy as np
import pandas as pd


def make_transactions(n=12000, seed=42, fraud_rate_hint=0.018):
    """Generate a reproducible synthetic, imbalanced transaction dataset."""
    rng = np.random.default_rng(seed)
    amount = np.clip(rng.lognormal(3.2, 1.0, n), 1, 2500)
    hour = rng.integers(0, 24, n)
    account_age = rng.integers(1, 2500, n)
    distance = np.clip(rng.gamma(1.4, 25, n), 0, 1000)
    velocity = rng.poisson(1.1, n)
    new_device = rng.binomial(1, .16, n)
    international = rng.binomial(1, .08, n)
    logit = (-5.1 + .0015 * amount + .045 * distance
             + .48 * velocity + 1.05 * new_device
             + .85 * international + .7 * ((hour <= 4) | (hour >= 23))
             - .00045 * account_age)
    p = 1 / (1 + np.exp(-logit))
    p = np.clip(p, 0.0005, 0.35)
    fraud = rng.binomial(1, p, n)
    return pd.DataFrame({
        "amount": amount.round(2),
        "hour": hour,
        "account_age_days": account_age,
        "distance_from_usual_km": distance.round(2),
        "transactions_last_hour": velocity,
        "new_device": new_device,
        "international": international,
        "fraud": fraud,
    })


def save_data(output="data/transactions.csv", n=12000, seed=42):
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = make_transactions(n=n, seed=seed)
    frame.to_csv(path, index=False)
    return frame
