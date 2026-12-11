"""Generate synthetic sample invoices plus their ground truth.

All companies are fictional. The set covers the routes and edge cases the pipeline must handle:

| file | route | what it exercises |
|---|---|---|
| inv_001_acme_cloud_usd.pdf      | text   | clean US invoice, sales tax, Net 30 |
| inv_002_shakti_traders_inr.pdf  | text   | Indian GST invoice: GSTIN, DD/MM/YYYY dates, lakh separators, discount |
| inv_003_northwind_eur_error.pdf | text   | the vendor's total is wrong, so the invoice must land in needs_review |
| inv_004_bluefin_receipt.png     | vision | photo/screenshot-style image, GBP |
| inv_005_scanned_kite.pdf        | vision | scanned PDF (image only, no text layer) |

Run:  python -m invoice.samples
"""

from __future__ import annotations

import io
import json
from datetime import date
from pathlib import Path
from typing import Any, Callable

SAMPLES = Path(__file__).resolve().parent.parent / "data" / "samples"


def _us(x: float) -> str:
    return f"{x:,.2f}"


def _eu(x: float) -> str:
    return f"{x:,.2f}".replace(",", "X").replace(".", ",").replace("X", ".")


def _indian(x: float) -> str:
    whole, frac = f"{x:.2f}".split(".")
    head, tail = whole[:-3], whole[-3:]
    groups = []
    while len(head) > 2:
        groups.insert(0, head[-2:])
        head = head[:-2]
    return ",".join(([head] if head else []) + groups + [tail]) + "." + frac


def _items(rows: list[tuple[str, float, float]]) -> list[dict[str, Any]]:
    return [{"description": d, "quantity": q, "unit_price": p, "amount": round(q * p, 2)} for d, q, p in rows]


def _truth(items, *, discount=0.0, tax_rate=None, tax=None, total=None, **header) -> dict[str, Any]:
    subtotal = round(sum(i["amount"] for i in items), 2)
    tax_amount = round((subtotal - discount) * tax_rate / 100, 2) if tax is None and tax_rate else (tax or 0.0)
    return {
        "vendor_tax_id": None, "vendor_address": None, "due_date": None, "po_number": None, "payment_terms": None,
        **header, "line_items": items, "subtotal": subtotal, "discount": discount, "tax_rate": tax_rate,
        "tax_amount": tax_amount, "total": round(subtotal - discount + tax_amount, 2) if total is None else total,
    }


SPECS: list[dict[str, Any]] = [
    {
        "file": "inv_001_acme_cloud_usd.pdf", "symbol": "$", "fmt": _us, "datefmt": "%b %d, %Y",
        "truth": _truth(_items([("Cloud compute – Standard tier (hours)", 720, 0.42), ("Managed PostgreSQL – 200 GB", 1, 180.0),
                                ("Premium support (monthly)", 1, 249.0)]), tax_rate=8.25,
                        vendor_name="Acme Cloud Services Inc.", vendor_tax_id="EIN 84-2219034",
                        vendor_address="500 Market St, San Francisco, CA 94105", customer_name="Lumen Analytics LLC",
                        invoice_number="ACS-2026-10482", invoice_date="2026-10-01", due_date="2026-10-31",
                        po_number="PO-7781", currency="USD", payment_terms="Net 30"),
    },
    {
        "file": "inv_002_shakti_traders_inr.pdf", "symbol": "INR ", "fmt": _indian, "datefmt": "%d/%m/%Y",
        "truth": _truth(_items([("Industrial safety helmets (ISI)", 120, 450.0), ("Hi-vis reflective jackets", 120, 380.0),
                                ("Steel-toe safety boots", 60, 1850.0)]), discount=5000.0, tax_rate=18.0,
                        vendor_name="Shakti Traders Pvt. Ltd.", vendor_tax_id="27AAPCS1234K1Z5",
                        vendor_address="Plot 14, MIDC Bhosari, Pune, Maharashtra 411026", customer_name="Varun Infra Projects",
                        invoice_number="ST/25-26/0917", invoice_date="2026-09-04", due_date="2026-10-04",
                        currency="INR", payment_terms="30 days"),
    },
    {
        "file": "inv_003_northwind_eur_error.pdf", "symbol": "€ ", "fmt": _eu, "datefmt": "%d.%m.%Y",
        # The printed total is 1,100 too high: a real-world vendor mistake that must reach a human.
        "truth": _truth(_items([("Beratung / consulting days", 6, 1150.0), ("Workshop materials", 1, 320.0)]), tax_rate=19.0,
                        tax=1371.8, total=9691.8, vendor_name="Northwind Beratung GmbH", vendor_tax_id="DE298374615",
                        vendor_address="Friedrichstraße 88, 10117 Berlin", customer_name="Helios Retail SE",
                        invoice_number="NW-26-0388", invoice_date="2026-11-12", due_date="2026-11-26",
                        currency="EUR", payment_terms="14 Tage netto"),
    },
    {
        "file": "inv_004_bluefin_receipt.png", "symbol": "£", "fmt": _us, "datefmt": "%d %b %Y",
        "truth": _truth(_items([("Website maintenance retainer", 1, 650.0), ("Stock photo licences", 4, 35.0)]), tax_rate=20.0,
                        vendor_name="Bluefin Studio Ltd", vendor_tax_id="GB 284 1937 22", customer_name="Harbour Coffee Co.",
                        invoice_number="BF-1123", invoice_date="2026-11-20", due_date="2026-12-04", currency="GBP",
                        payment_terms="Due in 14 days"),
    },
    {
        "file": "inv_005_scanned_kite.pdf", "symbol": "$", "fmt": _us, "datefmt": "%m/%d/%Y",
        "truth": _truth(_items([("Kite surfing lessons (2h)", 3, 120.0), ("Board rental (day)", 2, 45.0),
                                ("Wetsuit rental (day)", 2, 15.0)]),
                        vendor_name="Kite & Tide Outfitters", customer_name="Priya Raman",
                        invoice_number="KT-5521", invoice_date="2026-08-15", currency="USD", payment_terms="Paid by card"),
    },
]


def _lines(spec: dict[str, Any]) -> list[tuple[str, str]]:
    """The invoice as (style, text) lines, shared by the PDF and image renderers."""
    t, f, s = spec["truth"], spec["fmt"], spec["symbol"]
    d: Callable[[str], str] = lambda iso: date.fromisoformat(iso).strftime(spec["datefmt"])  # noqa: E731
    out = [("title", t["vendor_name"])]
    if t["vendor_address"]:
        out.append(("small", t["vendor_address"]))
    if t["vendor_tax_id"]:
        out.append(("small", f"Tax ID: {t['vendor_tax_id']}"))
    out += [("gap", ""), ("h", "INVOICE"), ("b", f"Invoice No: {t['invoice_number']}"), ("b", f"Invoice Date: {d(t['invoice_date'])}")]
    if t["due_date"]:
        out.append(("b", f"Due Date: {d(t['due_date'])}"))
    if t["po_number"]:
        out.append(("b", f"PO Number: {t['po_number']}"))
    out += [("gap", ""), ("b", f"Bill To: {t['customer_name']}"), ("gap", ""),
            ("row", "Description|Qty|Unit Price|Amount")]
    for li in t["line_items"]:
        out.append(("row", f"{li['description']}|{li['quantity']:g}|{s}{f(li['unit_price'])}|{s}{f(li['amount'])}"))
    out += [("gap", ""), ("tot", f"Subtotal|{s}{f(t['subtotal'])}")]
    if t["discount"]:
        out.append(("tot", f"Discount|-{s}{f(t['discount'])}"))
    if t["tax_rate"]:
        out.append(("tot", f"Tax ({t['tax_rate']:g}%)|{s}{f(t['tax_amount'])}"))
    out.append(("totb", f"TOTAL DUE|{s}{f(t['total'])}"))
    if t["payment_terms"]:
        out += [("gap", ""), ("small", f"Payment terms: {t['payment_terms']}")]
    return out


def _font_path(bold: bool = False) -> str | None:
    p = Path(f"/usr/share/fonts/truetype/dejavu/DejaVuSans{'-Bold' if bold else ''}.ttf")
    return str(p) if p.exists() else None


def render_pdf(spec: dict[str, Any], path: Path) -> None:
    from reportlab.lib.pagesizes import A4
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.pdfgen import canvas

    regular, bold = "Helvetica", "Helvetica-Bold"
    if _font_path():  # DejaVu has the € glyph that Helvetica lacks
        pdfmetrics.registerFont(TTFont("DejaVu", _font_path()))
        pdfmetrics.registerFont(TTFont("DejaVu-Bold", _font_path(True)))
        regular, bold = "DejaVu", "DejaVu-Bold"
    c = canvas.Canvas(str(path), pagesize=A4)
    w, h = A4
    y = h - 60
    cols = [50, 330, 400, 490]
    for style, text in _lines(spec):
        if style == "gap":
            y -= 10
            continue
        if style in ("row", "tot", "totb"):
            parts = text.split("|")
            c.setFont(bold if style == "totb" or parts[0] == "Description" else regular, 10)
            xs = cols if style == "row" else [400, 490]
            for x, part in zip(xs, parts):
                (c.drawRightString(x + 60, y, part) if x != 50 else c.drawString(x, y, part))
        else:
            size = {"title": 18, "h": 14, "small": 9}.get(style, 10)
            c.setFont(bold if style in ("title", "h") else regular, size)
            c.drawString(50, y, text)
        y -= 18
    c.showPage()
    c.save()


def render_png(spec: dict[str, Any]) -> bytes:
    from PIL import Image, ImageDraw, ImageFont

    def font(size: int, bold: bool = False):
        p = _font_path(bold)
        return ImageFont.truetype(p, size) if p else ImageFont.load_default(size=size)

    img = Image.new("RGB", (1100, 900), "white")
    dr = ImageDraw.Draw(img)
    y = 50
    for style, text in _lines(spec):
        if style == "gap":
            y += 14
            continue
        if style in ("row", "tot", "totb"):
            parts = text.split("|")
            f = font(22, style == "totb" or parts[0] == "Description")
            if style == "row":
                dr.text((50, y), parts[0], fill="black", font=f)
                right_edges = [640, 860, 1050]
                rest = parts[1:]
            else:
                right_edges, rest = [860, 1050], parts
            for right, part in zip(right_edges, rest):  # right-align numeric columns
                dr.text((right - dr.textlength(part, font=f), y), part, fill="black", font=f)
        else:
            size = {"title": 36, "h": 30, "small": 18}.get(style, 22)
            dr.text((50, y), text, fill="black", font=font(size, style in ("title", "h")))
        y += 34
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def generate(out: Path = SAMPLES) -> dict[str, Any]:
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.utils import ImageReader
    from reportlab.pdfgen import canvas

    out.mkdir(parents=True, exist_ok=True)
    truth = {}
    for spec in SPECS:
        path = out / spec["file"]
        if path.suffix == ".png":
            path.write_bytes(render_png(spec))
        elif "scanned" in path.name:  # image-only PDF: no text layer, like a scanner produces
            c = canvas.Canvas(str(path), pagesize=A4)
            c.drawImage(ImageReader(io.BytesIO(render_png(spec))), 30, 120, width=535, height=608)
            c.showPage()
            c.save()
        else:
            render_pdf(spec, path)
        truth[spec["file"]] = spec["truth"]
    (out / "ground_truth.json").write_text(json.dumps(truth, indent=2, ensure_ascii=False))
    return truth


if __name__ == "__main__":
    for name in generate():
        print("wrote", SAMPLES / name)
