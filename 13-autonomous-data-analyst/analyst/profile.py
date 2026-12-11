"""Deterministic dataset profiling: the first step, no LLM needed.

The profile tells the strategist what's in the data. The quality checks become warnings that every later agent sees,
so an early, cheap observation (e.g. duplicated rows) shapes how all later code is written.
"""

from __future__ import annotations

import pandas as pd


def profile(df: pd.DataFrame) -> tuple[str, list[str]]:
    lines = [f"Rows: {len(df):,}. Columns: {len(df.columns)}."]
    if "order_date" in df:
        lines.append(f"Date range: {df['order_date'].min():%Y-%m-%d} to {df['order_date'].max():%Y-%m-%d}.")
    lines.append("Columns:")
    for col in df.columns:
        s = df[col]
        if pd.api.types.is_bool_dtype(s):
            desc = f"bool, {s.mean():.1%} true"
        elif pd.api.types.is_numeric_dtype(s):
            desc = f"numeric, min {s.min():,.2f}, median {s.median():,.2f}, max {s.max():,.2f}"
        elif pd.api.types.is_datetime64_any_dtype(s):
            desc = "datetime"
        else:
            top = s.value_counts().head(6)
            desc = f"text, {s.nunique():,} distinct" + (": " + ", ".join(f"{k!r} {v:,}" for k, v in top.items()) if s.nunique() <= 40 else "")
        lines.append(f"- {col}: {desc}")

    warnings = []
    dup_rows = int(df.duplicated().sum())
    if dup_rows:
        warnings.append(f"{dup_rows} fully duplicated rows (exact duplicate orders); deduplicate with df.drop_duplicates() before summing")
    if "order_id" in df and df["order_id"].duplicated().sum() > dup_rows:
        warnings.append(f"{int(df['order_id'].duplicated().sum())} duplicated order_id values")
    for col in df.select_dtypes("number").columns:
        if col in ("units", "unit_price", "cost") and (df[col] < 0).any():
            warnings.append(f"{int((df[col] < 0).sum())} rows with negative {col} (likely data-entry errors)")
    nulls = df.isna().sum()
    for col, n in nulls[nulls > 0].items():
        warnings.append(f"{int(n)} missing values in {col}")
    if warnings:
        lines.append("Data quality warnings:\n" + "\n".join(f"- {w}" for w in warnings))
    return "\n".join(lines), warnings
