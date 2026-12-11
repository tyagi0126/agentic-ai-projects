"""Offline demo mode: a scripted model plays the four agents, so the full system runs without an API key.

It isn't a canned replay. The demo analyst writes real pandas code that runs in the real sandbox, and the demo reviewer
decides what to do next **from the numbers that code returned**: the worst month, then the worst region in that month,
then the failing app version. Change the data and the path changes. One recipe fails on its first attempt and fixes
itself, to show the analyst iterating on errors. The orchestrator, sandbox, guards and checkpointing are the
production code, unchanged.
"""

from __future__ import annotations

import json
import re
import time
from string import Template
from typing import Any, Callable, Optional

from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart, ToolReturnPart, UserPromptPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

# ---------------------------------------------------------------------------- the code the demo analyst writes
TREND = """d = df.drop_duplicates()
daily = d.groupby(d.order_date.dt.normalize()).revenue.sum()
monthly = daily.groupby(daily.index.to_period("M")).mean()
chg = (monthly.pct_change() * 100).round(1)
worst = chg.idxmin()
result = {"avg_daily_revenue": monthly.round(0), "mom_change_pct": chg.dropna(), "worst_month": str(worst),
          "prev_month": str(worst - 1), "worst_change_pct": float(chg.min()),
          "worst_month_avg_daily_revenue": float(monthly[worst].round(0))}
chart = {"kind": "line", "x": [str(p) for p in monthly.index], "y": monthly.round(0).tolist(),
         "title": "Average daily revenue by month"}"""

REGION = """d = df.drop_duplicates()
d["month"] = d.order_date.dt.to_period("M").astype(str)
sub = d[d.month.isin(["$prev", "$month"])]
days = sub.groupby("month").order_date.apply(lambda s: s.dt.normalize().nunique())
rev = sub.pivot_table(index="$region_col", columns="month", values="revenue", aggfunc="sum") / days
chg = ((rev["$month"] / rev["$prev"] - 1) * 100).round(1).sort_values()
result = {"avg_daily_revenue_by_region": rev.round(0), "change_pct": chg, "worst_region": chg.index[0],
          "worst_change_pct": float(chg.iloc[0]), "others_avg_change_pct": float(chg.iloc[1:].mean().round(1))}
chart = {"kind": "bar", "x": chg.index.tolist(), "y": chg.tolist(), "title": "Change in avg daily revenue, $month vs $prev (%)"}"""

SEGMENT = """d = df.drop_duplicates()
d = d[d.region == "$region"]
d = d.assign(month=d.order_date.dt.to_period("M").astype(str))
sub = d[d.month.isin(["$prev", "$month"])]
sub = sub.assign(segment=np.where(sub.app_version != "", sub.channel + " v" + sub.app_version, sub.channel),
                 failed=sub.payment_status == "failed")
rev = sub.pivot_table(index="segment", columns="month", values="revenue", aggfunc="sum").fillna(0)
fail = (sub[sub.month == "$month"].groupby("segment").failed.mean() * 100).round(1).sort_values(ascending=False)
result = {"revenue_by_segment": rev.round(0), "failure_rate_pct": fail, "worst_segment": fail.index[0],
          "worst_failure_rate_pct": float(fail.iloc[0]), "median_failure_rate_pct": float(fail.iloc[1:].median())}
chart = {"kind": "bar", "x": fail.index.tolist(), "y": fail.tolist(), "title": "Payment failure rate in $region, $month (%)"}"""

TIMELINE = """d = df.drop_duplicates()
d = d[(d.region == "$region") & (d.channel == "mobile_app")]
d = d.assign(failed=d.payment_status == "failed", week=d.order_date.dt.to_period("W").dt.start_time.dt.strftime("%Y-%m-%d"))
start = pd.Period("$month", "M").start_time - pd.Timedelta(days=45)
end = pd.Period("$month", "M").end_time + pd.Timedelta(days=45)
w = d[(d.order_date >= start) & (d.order_date <= end)]
rate = (w.pivot_table(index="week", columns="app_version", values="failed", aggfunc="mean") * 100).round(1)
v = d[d.app_version == "$version"]
weekly = rate["$version"].dropna()
high = weekly[weekly > 20]
avg_order = d[~d.failed].revenue.mean()
newer = sorted(x for x in d.app_version.unique() if x > "$version")
fix = d[d.app_version == newer[0]] if newer else d.iloc[0:0]
result = {"failure_rate_by_week_pct": rate, "first_order_on_version": str(v.order_date.min().date()),
          "fixed_in": newer[0] if newer else "not yet", "fix_first_seen": str(fix.order_date.min().date()) if len(fix) else "-",
          "fix_failure_rate_pct": float((fix.failed.mean() * 100).round(1)) if len(fix) else -1.0,
          "first_bad_week": high.index.min(), "last_bad_week": high.index.max(), "failed_orders": int(v.failed.sum()),
          "failure_rate_pct": float((v.failed.mean() * 100).round(1)), "est_lost_revenue": float(round(v.failed.sum() * avg_order, 0))}
chart = {"kind": "line", "x": rate.index.tolist(), "y": {c: rate[c].fillna(0).tolist() for c in rate.columns},
         "title": "$region mobile payment failure rate by week and app version (%)"}"""

RETURNS = """d = df.drop_duplicates()
mid = d.order_date.min() + (d.order_date.max() - d.order_date.min()) / 2
d = d.assign(half=np.where(d.order_date < mid, "first_half", "second_half"))
rate = (d.pivot_table(index="category", columns="half", values="returned", aggfunc="mean") * 100).round(1)
rate["change_pts"] = (rate.second_half - rate.first_half).round(1)
rate = rate.sort_values("change_pts", ascending=False)
result = {"return_rate_pct": rate, "worst_category": rate.index[0], "worst_change_pts": float(rate.change_pts.iloc[0]),
          "worst_second_half_rate_pct": float(rate.second_half.iloc[0])}
chart = {"kind": "bar", "x": rate.index.tolist(), "y": {"first half": rate.first_half.tolist(), "second half": rate.second_half.tolist()},
         "title": "Return rate by category (%)"}"""

SUPPLIER = """d = df.drop_duplicates()
d = d[d.category == "$category"].assign(month=lambda x: x.order_date.dt.to_period("M").astype(str))
rate = (d.pivot_table(index="month", columns="supplier", values="returned", aggfunc="mean") * 100).round(1)
overall = (d.groupby("supplier").returned.mean() * 100).sort_values(ascending=False)
worst = overall.index[0]
others = rate.drop(columns=[worst]).mean(axis=1)
since = (rate[worst] - others)[lambda s: s > 10].index.min()
result = {"return_rate_by_month_pct": rate, "worst_supplier": worst, "since": since,
          "worst_rate_since_pct": float(rate.loc[rate.index >= since, worst].mean().round(1)),
          "others_rate_since_pct": float(others[others.index >= since].mean().round(1)),
          "returned_orders": int(d[(d.supplier == worst) & (d.month >= since)].returned.sum())}
chart = {"kind": "line", "x": rate.index.tolist(), "y": {c: rate[c].tolist() for c in rate.columns},
         "title": "$category return rate by supplier (%)"}"""

PROMO = """d = df.drop_duplicates()
d = d[d.payment_status == "paid"].assign(promo=lambda x: x.promo_code.replace("", "(none)"))
p = d.groupby("promo").agg(orders=("order_id", "count"), revenue=("revenue", "sum"), margin=("margin", "sum"))
p["margin_pct"] = (p.margin / p.revenue * 100).round(1)
p = p.sort_values("margin_pct")
result = {"by_promo": p.round(1), "worst_promo": p.index[0], "worst_margin_pct": float(p.margin_pct.iloc[0]),
          "baseline_margin_pct": float(p.loc["(none)", "margin_pct"])}
chart = {"kind": "bar", "x": p.index.tolist(), "y": p.margin_pct.tolist(), "title": "Margin % by promotion"}"""

PROMO_CATEGORY = """d = df.drop_duplicates()
d = d[(d.payment_status == "paid") & (d.promo_code == "$promo")]
c = d.groupby("category").agg(orders=("order_id", "count"), revenue=("revenue", "sum"), margin=("margin", "sum"))
c["margin_pct"] = (c.margin / c.revenue * 100).round(1)
c = c.sort_values("margin")
result = {"by_category": c.round(1), "worst_category": c.index[0], "worst_margin_pct": float(c.margin_pct.iloc[0]),
          "total_loss": float(c[c.margin < 0].margin.sum().round(0)), "loss_making": c[c.margin < 0].index.tolist()}
chart = {"kind": "bar", "x": c.index.tolist(), "y": c.margin_pct.tolist(), "title": "Margin % under $promo by category"}"""

QUALITY = """total = df.revenue.sum()
clean = df.drop_duplicates()
result = {"duplicate_rows": int(df.duplicated().sum()), "negative_unit_rows": int((df.units < 0).sum()),
          "revenue_overstated_by": float(round(total - clean.revenue.sum(), 0)),
          "overstatement_pct": float(round((total / clean.revenue.sum() - 1) * 100, 2))}"""

GENERIC = """d = df.drop_duplicates()
q = $question
cols = ["region", "channel", "category", "supplier", "promo_code", "app_version"]
col = next((c for c in cols if c.replace("_", " ") in q or any(str(v).lower() in q for v in d[c].unique() if str(v))), "region")
g = d.groupby(col).agg(orders=("order_id", "count"), revenue=("revenue", "sum"), margin=("margin", "sum"), return_rate=("returned", "mean"))
g["margin_pct"] = (g.margin / g.revenue * 100).round(1)
g["return_rate"] = (g.return_rate * 100).round(1)
g = g.sort_values("revenue", ascending=False)
result = {"grouped_by": col, "table": g.round(1), "top": str(g.index[0]), "top_revenue": float(g.revenue.iloc[0].round(0))}
chart = {"kind": "bar", "x": [str(i) for i in g.index], "y": g.revenue.round(0).tolist(), "title": "Revenue by " + col}"""


# ---------------------------------------------------------------------------- recipes: question → code → answer → review
class Recipe:
    def __init__(self, pattern: str, code: str, answer: Callable[[dict, dict], dict], review: Callable[[dict, dict, bool], dict],
                 params: Callable[[re.Match], dict] = lambda m: {}, buggy: Optional[dict] = None):
        self.pattern, self.code, self.answer, self.review, self.params, self.buggy = re.compile(pattern, re.I), code, answer, review, params, buggy


def q_region(month: str, prev: str) -> str:
    return f"Which region drove the change in average daily revenue in {month} versus {prev}?"


def q_segment(region: str, month: str, prev: str) -> str:
    return f"Within {region} in {month}, which channel and app version drove the revenue change versus {prev}?"


def q_timeline(version: str, region: str, month: str) -> str:
    return f"When did payment failures on mobile_app v{version} in {region} start and stop, week by week around {month}?"


def _ans(answer: str, nums: dict, method: str, confidence: str = "high", caveats: Optional[list] = None) -> dict:
    return {"answer": answer, "key_numbers": nums, "method": method, "confidence": confidence, "caveats": caveats or []}


def _review(verdict: str, reasoning: str, insight: Optional[dict] = None, follow_ups: Optional[list] = None) -> dict:
    return {"verdict": verdict, "reasoning": reasoning, "insight": insight, "follow_ups": follow_ups or [], "skip": []}


def _drill_or_conclude(notable: bool, drill: bool, reasoning: str, follow_up: dict, insight: dict, quiet: str) -> dict:
    """Drill down while allowed; when the budget or depth forbids it, record what is already known as an insight."""
    if not notable:
        return _review("dead_end", quiet)
    if drill:
        return _review("drill_down", reasoning, follow_ups=[follow_up])
    return _review("insight", reasoning + " No more drill-downs allowed, so recording what is known.", insight)


def review_segment(r: dict, p: dict, drill: bool) -> dict:
    if r["worst_failure_rate_pct"] <= 3 * max(r["median_failure_rate_pct"], 1):
        return _review("dead_end", "Failure rates look normal across segments.")
    reasoning = (f"Failures are {r['worst_failure_rate_pct']}% on {r['worst_segment']} vs ~{r['median_failure_rate_pct']}% elsewhere: "
                 "a release problem, not demand.")
    version = r["worst_segment"].split(" v")[-1] if " v" in r["worst_segment"] else ""
    if drill and version:
        return _review("drill_down", reasoning + " Establish when it started and ended to size the damage.",
                       follow_ups=[{"question": q_timeline(version, p["region"], p["month"]), "priority": 5,
                                    "rationale": "date and size the incident"}])
    return _review("insight", reasoning, {"title": f"{r['worst_segment']} payments failing in {p['region']} ({r['worst_failure_rate_pct']}%)",
                                          "detail": reasoning, "severity": "high"})


RECIPES = [
    Recipe(r"month by month", TREND,
           lambda r, p: _ans(f"Average daily revenue fell {abs(r['worst_change_pct'])}% in {r['worst_month']} versus {r['prev_month']}, "
                             f"the largest month-on-month change of the year (to {r['worst_month_avg_daily_revenue']:,.0f}/day).",
                             {"worst_change_pct": r["worst_change_pct"], "worst_month_avg_daily_revenue": r["worst_month_avg_daily_revenue"]},
                             "Deduplicated orders, daily revenue averaged per month, month-on-month % change"),
           lambda r, p, drill: _drill_or_conclude(
               r["worst_change_pct"] < -5, drill,
               f"A {abs(r['worst_change_pct'])}% drop in {r['worst_month']} is the largest swing and isn't seasonal. Find where it is concentrated.",
               {"question": q_region(r["worst_month"], r["prev_month"]), "priority": 5, "rationale": f"locate the {r['worst_month']} drop"},
               {"title": f"Revenue fell {abs(r['worst_change_pct'])}% in {r['worst_month']} (cause not yet isolated)",
                "detail": "Largest month-on-month drop of the year.", "severity": "medium"},
               "No unusual monthly movement.")),
    Recipe(r"Which region drove the change in average daily revenue in (\d{4}-\d{2}) versus (\d{4}-\d{2})", REGION,
           lambda r, p: _ans(f"{r['worst_region']} average daily revenue fell {abs(r['worst_change_pct'])}% in {p['month']} versus "
                             f"{p['prev']}, while the other regions averaged {r['others_avg_change_pct']:+}%.",
                             {"worst_change_pct": r["worst_change_pct"], "others_avg_change_pct": r["others_avg_change_pct"]},
                             "Avg daily revenue per region in both months, % change"),
           lambda r, p, drill: _review("drill_down", f"The drop is concentrated in {r['worst_region']} ({r['worst_change_pct']}% vs "
                                       f"{r['others_avg_change_pct']:+}% elsewhere). Break it down by channel and app version.",
                                       follow_ups=[{"question": q_segment(r["worst_region"], p["month"], p["prev"]), "priority": 5,
                                                    "rationale": f"isolate the {r['worst_region']} drop"}])
           if drill and r["worst_change_pct"] < r["others_avg_change_pct"] - 10
           else _review("insight", "Concentrated in one region.", {"title": f"{r['worst_region']} revenue fell {abs(r['worst_change_pct'])}% in {p['month']}",
                                                                 "detail": "Region-specific drop.", "severity": "medium"}),
           params=lambda m: {"month": m.group(1), "prev": m.group(2), "region_col": "region"},
           buggy={"region_col": "Region"}),  # first attempt uses the wrong column name, then fixes it
    Recipe(r"Within (\S+) in (\d{4}-\d{2}), which channel and app version drove the revenue change versus (\d{4}-\d{2})", SEGMENT,
           lambda r, p: _ans(f"In {p['region']}, '{r['worst_segment']}' had a {r['worst_failure_rate_pct']}% payment failure rate in "
                             f"{p['month']} (median of other segments: {r['median_failure_rate_pct']}%). Failed payments book no revenue.",
                             {"worst_failure_rate_pct": r["worst_failure_rate_pct"], "median_failure_rate_pct": r["median_failure_rate_pct"]},
                             "Revenue and payment failure rate by channel/app version"),
           review_segment,
           params=lambda m: {"region": m.group(1), "month": m.group(2), "prev": m.group(3)}),
    Recipe(r"payment failures on mobile_app v([\d.]+) in (\S+) start and stop, week by week around (\d{4}-\d{2})", TIMELINE,
           lambda r, p: _ans(f"App v{p['version']} failed {r['failure_rate_pct']}% of {p['region']} mobile payments ({r['failed_orders']} orders, "
                             f"about {r['est_lost_revenue']:,.0f} in lost revenue). First v{p['version']} order {r['first_order_on_version']}; "
                             f"v{r['fixed_in']} (first seen {r['fix_first_seen']}) fails only {r['fix_failure_rate_pct']}%, but users who "
                             f"haven't updated keep failing (weeks above 20%: {r['first_bad_week']} to {r['last_bad_week']}).",
                             {"failure_rate_pct": r["failure_rate_pct"], "failed_orders": r["failed_orders"], "est_lost_revenue": r["est_lost_revenue"]},
                             "Weekly failure rate by app version; lost revenue = failed orders × average paid order value",
                             caveats=["Lost revenue assumes failed orders would have converted at the average order value"]),
           lambda r, p, drill: _review("insight", "Root cause found: one app release, one region, a clear start and end date.",
                                       {"title": f"App v{p['version']} payment failures in {p['region']}: {r['failure_rate_pct']}% of mobile orders failed, "
                                                 f"~{r['est_lost_revenue']:,.0f} revenue lost",
                                        "detail": f"v{p['version']} shipped {r['first_order_on_version']}; {r['failed_orders']} {p['region']} mobile orders on "
                                                  f"it failed at payment. v{r['fixed_in']} ({r['fix_first_seen']}) fixed it ({r['fix_failure_rate_pct']}% failures), "
                                                  f"but users still on v{p['version']} keep failing. Other versions and regions were unaffected. "
                                                  f"This explains the {p['month']} revenue dip.",
                                        "severity": "high",
                                        "recommendation": f"Force-update remaining v{p['version']} users; add payment-failure alerts per app version and region "
                                                          "to release monitoring; contact affected customers with a recovery offer."}),
           params=lambda m: {"version": m.group(1), "region": m.group(2), "month": m.group(3)}),
    Recipe(r"return rates", RETURNS,
           lambda r, p: _ans(f"{r['worst_category']} return rate rose {r['worst_change_pts']} points to {r['worst_second_half_rate_pct']}% "
                             "in the second half of the year, the largest increase of any category.",
                             {"worst_change_pts": r["worst_change_pts"], "worst_second_half_rate_pct": r["worst_second_half_rate_pct"]},
                             "Return rate by category, first vs second half of the period"),
           lambda r, p, drill: _drill_or_conclude(
               r["worst_change_pts"] > 2, drill,
               f"{r['worst_category']} returns jumped {r['worst_change_pts']} pts. Check whether a supplier is behind it.",
               {"question": f"Which suppliers drive the rising return rate in {r['worst_category']}, and since when?",
                "priority": 4, "rationale": "find the source of the returns"},
               {"title": f"{r['worst_category']} return rate up {r['worst_change_pts']} pts to {r['worst_second_half_rate_pct']}%",
                "detail": "Largest return-rate increase of any category; source not yet isolated.", "severity": "medium"},
               "Return rates are stable.")),
    Recipe(r"Which suppliers drive the rising return rate in (\w+)", SUPPLIER,
           lambda r, p: _ans(f"{r['worst_supplier']} {p['category']} has been returned {r['worst_rate_since_pct']}% of the time since {r['since']} "
                             f"versus {r['others_rate_since_pct']}% for other suppliers ({r['returned_orders']} returned orders).",
                             {"worst_rate_since_pct": r["worst_rate_since_pct"], "others_rate_since_pct": r["others_rate_since_pct"],
                              "returned_orders": r["returned_orders"]}, "Monthly return rate by supplier within the category"),
           lambda r, p, drill: _review("insight", "One supplier, with a clear start month.",
                                       {"title": f"{r['worst_supplier']} {p['category']} returns at {r['worst_rate_since_pct']}% since {r['since']} "
                                                 f"(vs {r['others_rate_since_pct']}% for other suppliers)",
                                        "detail": f"{r['returned_orders']} {r['worst_supplier']} orders returned since {r['since']}; other "
                                                  f"{p['category']} suppliers are unchanged, which points to a product or batch quality issue.",
                                        "severity": "high", "recommendation": f"Open a quality review with {r['worst_supplier']}; "
                                                                              "pause promotion of their products until return reasons are analysed."}),
           params=lambda m: {"category": m.group(1)}),
    Recipe(r"promotions make or lose money", PROMO,
           lambda r, p: _ans(f"{r['worst_promo']} earns a {r['worst_margin_pct']}% margin versus {r['baseline_margin_pct']}% on full-price orders.",
                             {"worst_margin_pct": r["worst_margin_pct"], "baseline_margin_pct": r["baseline_margin_pct"]},
                             "Paid orders, margin / revenue by promo code"),
           lambda r, p, drill: _drill_or_conclude(
               r["worst_margin_pct"] < r["baseline_margin_pct"] - 10, drill,
               f"{r['worst_promo']} cuts margin far below baseline. Find which categories it makes unprofitable.",
               {"question": f"Which categories lose money under {r['worst_promo']}?", "priority": 4, "rationale": "locate the margin loss"},
               {"title": f"{r['worst_promo']} margin only {r['worst_margin_pct']}% vs {r['baseline_margin_pct']}% at full price",
                "detail": "The promotion erodes most of the margin.", "severity": "medium"},
               "Promotions are within normal margins.")),
    Recipe(r"Which categories lose money under (\w+)", PROMO_CATEGORY,
           lambda r, p: _ans(f"Under {p['promo']}, {', '.join(r['loss_making']) or 'no category'} lost money: {r['worst_category']} margin was "
                             f"{r['worst_margin_pct']}% (total loss {abs(r['total_loss']):,.0f}).",
                             {"worst_margin_pct": r["worst_margin_pct"], "total_loss": r["total_loss"]}, "Margin by category for promo orders"),
           lambda r, p, drill: _review("insight", "Promo depth exceeds the category's base margin.",
                                       {"title": f"{p['promo']} makes {r['worst_category']} loss-making ({r['worst_margin_pct']}% margin, "
                                                 f"{abs(r['total_loss']):,.0f} lost)",
                                        "detail": f"A blanket discount larger than {r['worst_category']}'s base margin turns every promo sale into a loss.",
                                        "severity": "medium", "recommendation": f"Exclude low-margin categories like {r['worst_category']} from "
                                                                                f"{p['promo']}, or cap the discount at the category margin."}),
           params=lambda m: {"promo": m.group(1)}),
    Recipe(r"data quality", QUALITY,
           lambda r, p: _ans(f"{r['duplicate_rows']} duplicated orders overstate revenue by {r['revenue_overstated_by']:,.0f} "
                             f"({r['overstatement_pct']}%); {r['negative_unit_rows']} rows have negative units.",
                             {"duplicate_rows": r["duplicate_rows"], "negative_unit_rows": r["negative_unit_rows"],
                              "revenue_overstated_by": r["revenue_overstated_by"]}, "duplicated() and sign checks"),
           lambda r, p, drill: _review("insight", "Small but real; every analysis already deduplicates.",
                                       {"title": f"{r['duplicate_rows']} duplicated orders overstate revenue by {r['overstatement_pct']}%",
                                        "detail": f"Plus {r['negative_unit_rows']} rows with negative quantities. The team deduplicated before every analysis.",
                                        "severity": "low", "recommendation": "Add a unique constraint on order_id and validate units > 0 at ingestion."})),
]
GENERIC_RECIPE = Recipe(r".*", GENERIC,
                        lambda r, p: _ans(f"Breakdown by {r['grouped_by']}: '{r['top']}' leads with {r['top_revenue']:,.0f} revenue. "
                                          "(Demo mode answers free-form questions with a generic breakdown.)",
                                          {"top_revenue": r["top_revenue"]}, f"Group by {r['grouped_by']}", "medium",
                                          ["Generic breakdown: demo mode has no LLM to write bespoke code"]),
                        lambda r, p, drill: _review("dead_end", f"Breakdown by {r['grouped_by']} computed; nothing beyond the existing findings."),
                        params=lambda m: {})


def match(question: str) -> tuple[Recipe, dict]:
    for rec in RECIPES:
        m = rec.pattern.search(question)
        if m:
            return rec, rec.params(m)
    return GENERIC_RECIPE, {"question": json.dumps(question.lower())}


def _code(rec: Recipe, params: dict, buggy: bool) -> str:
    return Template(rec.code).safe_substitute({**params, **(rec.buggy if buggy and rec.buggy else {})})


# ---------------------------------------------------------------------------- the scripted "model"
STRATEGY = {"questions": [
    {"question": "How has average daily revenue changed month by month, and which month changed most?",
     "rationale": "revenue trend; any break in it points to a problem", "priority": 5},
    {"question": "Which product categories have the highest return rates, and are any getting worse?",
     "rationale": "returns erode revenue and signal quality issues", "priority": 4},
    {"question": "Which promotions make or lose money, by margin?", "rationale": "discounts can destroy margin", "priority": 4},
    {"question": "How much do the data quality issues (duplicates, negative units) affect the totals?",
     "rationale": "the profile flagged them; size the bias", "priority": 2},
]}


def _prompt(messages: list[ModelMessage]) -> str:
    for m in messages:
        for p in getattr(m, "parts", []):
            if isinstance(p, UserPromptPart) and isinstance(p.content, str):
                return p.content
    return ""


def _result(tool_text: str) -> dict:
    m = re.search(r"^result = (.*)$", tool_text, re.M)
    return json.loads(m.group(1)) if m else {}


def _final(info: AgentInfo, args: dict) -> ModelResponse:
    return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, args)])


def demo_brain(delay_s: float = 0.0) -> Callable[[list[ModelMessage], AgentInfo], ModelResponse]:
    def brain(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        time.sleep(delay_s)
        role = re.search(r"ROLE: (\w+)", str(info.instructions or "")).group(1)
        prompt = _prompt(messages)
        if role == "STRATEGIST":
            return _final(info, STRATEGY)

        if role == "ANALYST":
            question = re.search(r"^Question q\d+: (.*)$", prompt, re.M).group(1)
            rec, params = match(question)
            returns = [str(p.content) for m in messages for p in getattr(m, "parts", [])
                       if isinstance(p, ToolReturnPart) and p.tool_name == "run_python"]
            if not returns:
                return ModelResponse(parts=[ToolCallPart("run_python", {"code": _code(rec, params, buggy=True)})])
            if returns[-1].startswith("ERROR") and len(returns) < 3:  # read the error, fix the code
                return ModelResponse(parts=[ToolCallPart("run_python", {"code": _code(rec, params, buggy=False)})])
            ok = next((r for r in reversed(returns) if "result = " in r and not r.startswith("ERROR")), None)
            if ok is None:
                return _final(info, _ans("The analysis code failed; no answer.", {}, "", "low", ["code failed"]))
            return _final(info, rec.answer(_result(ok), params))

        if role == "REVIEWER":
            question = re.search(r"^Reviewed question q\d+ \(depth \d+, origin \w+\): (.*)$", prompt, re.M).group(1)
            rec, params = match(question)
            last = re.search(r"^Last code result:\n(.*?)\n\nAll questions:", prompt, re.M | re.S).group(1)
            return _final(info, rec.review(_result(last), params, "No more drill-downs possible" not in prompt))

        if role == "REPORTER":
            insights = re.findall(r"^- \[(\w+)\] (.*)\n  (.*)\n  numbers: .*(?:\n  recommendation: (.*))?", prompt, re.M)
            order = {"high": 0, "medium": 1, "low": 2}
            insights.sort(key=lambda i: order.get(i[0], 3))
            head = insights[0][1] if insights else "No significant issues found"
            findings = "\n".join(f"{n}. **{t}** ({sev}). {d}" for n, (sev, t, d, _) in enumerate(insights, 1))
            actions = "\n".join(f"- {r}" for *_, r in insights if r)
            dq = re.search(r"Data quality warnings:\n(.*?)\n\nNot investigated:", prompt, re.S)
            notdone = re.search(r"Not investigated:\n(.*?)\n\nWhy the investigation stopped", prompt, re.S)
            return ModelResponse(parts=[TextPart(
                f"# {head}\n\n*Demo mode: scripted agents, real data and real code execution.*\n\n## Key findings\n{findings or '- none'}\n\n"
                f"## Recommended actions\n{actions or '- none'}\n\n## Data quality and caveats\n{dq.group(1) if dq else '- none'}\n\n"
                f"## Not yet investigated\n{notdone.group(1) if notdone else '- none'}")])
        raise ValueError(f"unknown role {role}")
    return brain


def demo_model(delay_s: float = 0.8) -> FunctionModel:
    return FunctionModel(demo_brain(delay_s), model_name="demo-analyst-team")
