"""Synthetic telecom-churn dataset with a known ground truth.

Churn is drawn from a logistic model with chosen effects (month-to-month contracts, short tenure,
support tickets, fibre without tech support, …). That lets the tests check that SHAP recovers
the real drivers, which a real-world dataset can't offer.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

CATEGORICAL = ["contract", "internet_service", "payment_method", "tech_support", "paperless_billing", "region"]
NUMERIC = ["tenure_months", "monthly_charges", "support_tickets_90d", "num_services", "senior_citizen"]
FEATURES = NUMERIC + CATEGORICAL

CATEGORIES = {
    "contract": ["month-to-month", "one-year", "two-year"],
    "internet_service": ["fiber", "dsl", "none"],
    "payment_method": ["electronic_check", "credit_card", "bank_transfer", "upi"],
    "tech_support": ["yes", "no"],
    "paperless_billing": ["yes", "no"],
    "region": ["North", "South", "East", "West"],
}


def generate(n: int = 6000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    contract = rng.choice(CATEGORIES["contract"], n, p=[0.55, 0.25, 0.20])
    tenure = np.where(contract == "month-to-month", rng.integers(1, 40, n), rng.integers(6, 73, n))
    internet = rng.choice(CATEGORIES["internet_service"], n, p=[0.45, 0.4, 0.15])
    tech = np.where(internet == "none", "no", rng.choice(["yes", "no"], n, p=[0.35, 0.65]))
    services = np.clip(rng.poisson(2.5, n) + (internet != "none"), 1, 6)
    monthly = np.round(18 + 9 * services + np.where(internet == "fiber", 25, np.where(internet == "dsl", 10, 0)) + rng.normal(0, 6, n), 2)
    tickets = rng.poisson(np.where(internet == "fiber", 1.2, 0.6))
    payment = rng.choice(CATEGORIES["payment_method"], n, p=[0.3, 0.25, 0.2, 0.25])
    paperless = rng.choice(["yes", "no"], n, p=[0.6, 0.4])
    senior = rng.binomial(1, 0.16, n)
    region = rng.choice(CATEGORIES["region"], n)

    logit = (
        -2.3
        + 1.7 * (contract == "month-to-month") - 0.9 * (contract == "two-year")
        - 0.045 * tenure
        + 0.018 * (monthly - 70)
        + 0.45 * tickets
        + 0.55 * (internet == "fiber") - 0.75 * (tech == "yes")
        + 0.6 * (payment == "electronic_check")
        - 0.12 * services
        + 0.35 * senior
        + 0.15 * (paperless == "yes")
        + rng.normal(0, 0.35, n)
    )
    churned = rng.binomial(1, 1 / (1 + np.exp(-logit)))
    return pd.DataFrame({
        "customer_id": [f"C{i:05d}" for i in range(1, n + 1)],
        "tenure_months": tenure, "monthly_charges": monthly, "support_tickets_90d": tickets,
        "num_services": services, "senior_citizen": senior, "contract": contract, "internet_service": internet,
        "payment_method": payment, "tech_support": tech, "paperless_billing": paperless, "region": region,
        "churned": churned,
    })
