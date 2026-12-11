"""Deterministic business rules applied after extraction.

The LLM reads, and code checks. These checks catch two different things:
* **extraction errors**: the model misread a digit, so the arithmetic no longer adds up
* **document errors**: the invoice *itself* is wrong (vendors make mistakes too), which AP should catch before paying
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

from invoice.schema import Invoice

KNOWN_CURRENCIES = {"USD", "EUR", "GBP", "INR", "JPY", "AUD", "CAD", "SGD", "AED", "CHF", "CNY"}


@dataclass
class Issue:
    field: str
    severity: str  # "error" | "warning"
    message: str

    def dict(self) -> dict:
        return asdict(self)


def _close(a: float, b: float, tol: float = 0.011) -> bool:
    return abs(a - b) <= max(tol, abs(b) * 1e-6)


def validate(inv: Invoice) -> list[Issue]:
    issues: list[Issue] = []
    for i, li in enumerate(inv.line_items):
        if not _close(li.quantity * li.unit_price, li.amount):
            issues.append(Issue(f"line_items[{i}].amount", "error",
                                f"{li.quantity:g} × {li.unit_price:,.2f} = {li.quantity * li.unit_price:,.2f}, but the line says {li.amount:,.2f}"))
        if li.amount < 0 or li.quantity <= 0:
            issues.append(Issue(f"line_items[{i}]", "warning", "Non-positive quantity or negative amount (credit line?)"))

    lines_sum = round(sum(li.amount for li in inv.line_items), 2)
    if not _close(lines_sum, inv.subtotal):
        issues.append(Issue("subtotal", "error", f"Line items sum to {lines_sum:,.2f}, but the subtotal is {inv.subtotal:,.2f}"))

    expected_total = round(inv.subtotal - inv.discount + inv.tax_amount, 2)
    if not _close(expected_total, inv.total):
        issues.append(Issue("total", "error",
                            f"subtotal − discount + tax = {expected_total:,.2f}, but the total is {inv.total:,.2f}"))

    if inv.tax_rate is not None:
        expected_tax = round((inv.subtotal - inv.discount) * inv.tax_rate / 100, 2)
        if not _close(expected_tax, inv.tax_amount, tol=0.02):
            issues.append(Issue("tax_amount", "warning",
                                f"{inv.tax_rate:g}% of {inv.subtotal - inv.discount:,.2f} is {expected_tax:,.2f}, but the tax is {inv.tax_amount:,.2f}"))

    if inv.due_date and inv.due_date < inv.invoice_date:
        issues.append(Issue("due_date", "error", "Due date is before the invoice date"))
    if inv.currency not in KNOWN_CURRENCIES:
        issues.append(Issue("currency", "warning", f"Unusual currency code {inv.currency!r}"))
    if inv.total <= 0:
        issues.append(Issue("total", "warning", "Total is zero or negative"))
    return issues


def has_errors(issues: list[Issue]) -> bool:
    return any(i.severity == "error" for i in issues)
