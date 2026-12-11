"""Synthetic e-commerce orders with *planted* problems, so you can check whether the agent team finds them.

One row per order, Dec 2025 – Nov 2026, about 30k rows. Hidden in it:

1. **Payment bug.** Mobile app v5.2 (released 2026-08-25, replaced by v5.3 on 2026-10-06) fails most payments in
   **EU-West**. Failed orders have revenue 0, so September revenue dips and recovers in October.
2. **Bad supplier.** From May 2026, **Footwear** from supplier **StrideCo** is returned about 30% of the time
   (baseline ~6%).
3. **Loss-making promo.** **SUMMER25** (25% off, Jun–Aug) pushes **Electronics** margins below zero.
4. **Data quality.** Duplicated order rows and a few negative quantities.

``GROUND_TRUTH`` describes these for tests and for the UI's "did it find them?" scorecard.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

REGIONS = {"NA-East": 0.22, "NA-West": 0.17, "EU-West": 0.34, "EU-North": 0.11, "APAC": 0.16}
CHANNELS = {"web": 0.40, "mobile_app": 0.45, "marketplace": 0.15}
CATEGORIES = {  # share, base price, base margin
    "Electronics": (0.22, 180.0, 0.14), "Footwear": (0.18, 85.0, 0.42), "Apparel": (0.25, 45.0, 0.48),
    "Home": (0.20, 60.0, 0.38), "Beauty": (0.15, 28.0, 0.55)}
SUPPLIERS = {"Electronics": ["VoltWorks", "Nexa"], "Footwear": ["StrideCo", "TrailMark", "Pace&Co"],
             "Apparel": ["Loom", "ThreadLine"], "Home": ["Hearth", "Nook"], "Beauty": ["Glow", "Pure"]}
BUG_START, BUG_FIX = pd.Timestamp("2026-08-25"), pd.Timestamp("2026-10-06")

GROUND_TRUTH = [
    {"id": "payment_bug", "keywords": ["5.2", "EU-West", "payment"], "summary": "App v5.2 payment failures in EU-West (Sep dip)"},
    {"id": "supplier_returns", "keywords": ["StrideCo", "return"], "summary": "StrideCo Footwear return spike from May"},
    {"id": "promo_margin", "keywords": ["SUMMER25", "Electronics"], "summary": "SUMMER25 makes Electronics loss-making"},
    {"id": "data_quality", "keywords": ["duplicate"], "summary": "Duplicated orders and negative quantities"},
]


def _app_version(date: pd.Timestamp, rng: np.random.Generator) -> str:
    if date < pd.Timestamp("2026-04-01"):
        return "5.0"
    if date < BUG_START:
        return "5.1"
    if date < BUG_FIX:  # v5.2 adoption ramps up over the first week
        return "5.2" if rng.random() < min(0.95, 0.3 + 0.1 * (date - BUG_START).days) else "5.1"
    return "5.3" if rng.random() < 0.9 else "5.2"


def generate(n_days: int = 365, orders_per_day: float = 80.0, seed: int = 11) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    days = pd.date_range("2025-12-01", periods=n_days, freq="D")
    rows = []
    cat_names, cat_p = list(CATEGORIES), np.array([v[0] for v in CATEGORIES.values()])
    for day in days:
        months_in = (day.year - 2025) * 12 + day.month - 12
        season = (1 + 0.012 * months_in) * (1.15 if day.month in (6, 7, 8) else 1.0) * (1.15 if day.month == 11 else 1.0)
        for _ in range(rng.poisson(orders_per_day * season)):
            region = rng.choice(list(REGIONS), p=list(REGIONS.values()))
            channel = rng.choice(list(CHANNELS), p=list(CHANNELS.values()))
            category = rng.choice(cat_names, p=cat_p / cat_p.sum())
            _, base_price, base_margin = CATEGORIES[category]
            supplier = rng.choice(SUPPLIERS[category])
            version = _app_version(day, rng) if channel == "mobile_app" else ""
            units = int(rng.choice([1, 1, 1, 2, 2, 3]))
            unit_price = round(float(base_price * rng.lognormal(0, 0.25)), 2)
            promo, discount = "", 0.0
            if day.month in (6, 7, 8) and rng.random() < 0.35:
                promo, discount = "SUMMER25", 0.25
            elif rng.random() < 0.08:
                promo, discount = "WELCOME10", 0.10
            gross = units * unit_price
            value = round(gross * (1 - discount), 2)
            cost = round(gross * (1 - base_margin) * rng.normal(1, 0.03), 2)
            fail_p = 0.9 if (version == "5.2" and region == "EU-West") else 0.02
            paid = rng.random() >= fail_p
            return_p = 0.30 if (supplier == "StrideCo" and day >= pd.Timestamp("2026-05-01")) else (0.06 if category in ("Footwear", "Apparel") else 0.03)
            rows.append({
                "order_date": day + pd.Timedelta(minutes=int(rng.integers(0, 1440))), "customer_id": f"C{int(rng.integers(1, 9000)):05d}",
                "region": region, "channel": channel, "app_version": version, "category": category, "supplier": supplier,
                "units": units, "unit_price": unit_price, "promo_code": promo, "discount_pct": discount,
                "payment_status": "paid" if paid else "failed", "revenue": value if paid else 0.0,
                "cost": cost if paid else 0.0, "returned": bool(paid and rng.random() < return_p)})
    df = pd.DataFrame(rows).sort_values("order_date").reset_index(drop=True)
    df.insert(0, "order_id", [f"O{i:06d}" for i in range(1, len(df) + 1)])
    df["margin"] = (df["revenue"] - df["cost"]).round(2)
    # data-quality problems
    dupes = df.sample(45, random_state=seed)
    bad = df.sample(12, random_state=seed + 1).index
    df.loc[bad, "units"] = -df.loc[bad, "units"]
    return pd.concat([df, dupes]).sort_values("order_date").reset_index(drop=True)


def ensure_dataset(path: str | Path = "data/orders.csv") -> Path:
    path = Path(path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        generate().to_csv(path, index=False)
    return path


def load(path: str | Path = "data/orders.csv") -> pd.DataFrame:
    return pd.read_csv(ensure_dataset(path), parse_dates=["order_date"], keep_default_na=False,
                       dtype={"app_version": str, "promo_code": str})


def scorecard(insight_texts: list[str]) -> list[dict]:
    """Which planted problems the team found: an insight must mention all of a problem's keywords."""
    texts = [t.lower() for t in insight_texts]
    return [{**g, "found": any(all(k.lower() in t for k in g["keywords"]) for t in texts)} for g in GROUND_TRUTH]
