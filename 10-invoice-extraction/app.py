"""Streamlit review UI: document on the left, extracted and editable fields on the right, live validation, approve.

Run:  streamlit run app.py
"""

from __future__ import annotations

import base64
import json
from pathlib import Path

import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from pydantic import ValidationError

from invoice.extract import InvoiceExtractor, load_document, render_pdf
from invoice.samples import SAMPLES
from invoice.schema import Invoice
from invoice.store import InvoiceStore
from invoice.validate import validate

load_dotenv()
st.set_page_config(page_title="Invoice Extraction", page_icon="🧾", layout="wide")
store = st.cache_resource(InvoiceStore)()
TRUTH = json.loads((SAMPLES / "ground_truth.json").read_text())

st.title("🧾 Invoice extraction with self-correction and human review")
st.caption("PDF text layer → text LLM · images and scans → vision LLM · Pydantic schema · arithmetic checks · re-read loop · approval queue")

# ------------------------------------------------------------------ input
with st.sidebar:
    st.header("Document")
    source = st.radio("Source", ["Sample invoice", "Upload"], horizontal=True)
    if source == "Sample invoice":
        name = st.selectbox("Sample", list(TRUTH))
        data = (SAMPLES / name).read_bytes()
        offline = st.toggle("Offline demo (no API key)", value=False,
                            help="Replays the sample's reference JSON instead of calling an LLM. Validation, the re-read "
                                 "loop and routing still run for real.")
    else:
        up = st.file_uploader("PDF, PNG, JPG or WEBP", type=["pdf", "png", "jpg", "jpeg", "webp"])
        if not up:
            st.info("Upload an invoice to begin.")
            st.stop()
        name, data, offline = up.name, up.getvalue(), False
    run = st.button("Extract", type="primary", width="stretch")


def extractor_for(offline_name: str | None) -> InvoiceExtractor:
    if offline_name:
        from langchain_core.language_models.fake_chat_models import FakeListChatModel

        replay = json.dumps(TRUTH[offline_name])
        fake = FakeListChatModel(responses=[replay] * 3)
        return InvoiceExtractor(fake, fake)
    from invoice.llm import get_text_llm, get_vision_llm

    return InvoiceExtractor(get_text_llm(), get_vision_llm())


try:
    doc = load_document(data, name)
except ValueError as e:
    st.error(str(e))
    st.stop()

if run:
    with st.spinner(f"Extracting via the {doc.kind} route…"):
        try:
            st.session_state["result"] = (name, extractor_for(name if offline else None).extract(doc))
        except Exception as e:  # noqa: BLE001
            st.error(f"Extraction failed: {type(e).__name__}: {e}")

left, right = st.columns([5, 6])
with left:
    st.subheader(f"📄 {name}")
    st.caption(f"Route: **{'text layer → text LLM' if doc.kind == 'text' else 'image → vision LLM'}** · {doc.pages} page(s)")
    pages = doc.images_b64 if doc.images_b64 else render_pdf(data, scale=1.5)
    for b64 in pages:
        st.image(base64.b64decode(b64), width="stretch")
    if doc.kind == "text":
        with st.expander("Text the LLM sees"):
            st.code(doc.text, language=None)

with right:
    stored = st.session_state.get("result")
    if not stored or stored[0] != name:
        st.info("Click **Extract** in the sidebar.")
    else:
        res = stored[1]
        badge = {"auto_approved": ("success", "✅ Auto-approved: all checks pass"),
                 "needs_review": ("warning", "🟠 Needs review: checks failed after a re-read"),
                 "failed": ("error", "❌ Extraction failed")}[res.status]
        getattr(st, badge[0])(badge[1])
        m = st.columns(3)
        m[0].metric("Attempts", res.attempts)
        m[1].metric("Route", res.route)
        m[2].metric("Latency", f"{res.latency_ms} ms")
        with st.expander("Self-correction trace"):
            for h in res.history:
                st.write("•", h)

        if res.invoice:
            inv = res.invoice.model_dump(mode="json")
            st.subheader("Review & edit")
            c1, c2 = st.columns(2)
            header = {}
            for i, f in enumerate(["vendor_name", "vendor_tax_id", "customer_name", "invoice_number", "invoice_date",
                                   "due_date", "po_number", "currency", "payment_terms"]):
                header[f] = (c1 if i % 2 == 0 else c2).text_input(f, value=inv.get(f) or "", key=f"{name}-{f}") or None
            items = st.data_editor(pd.DataFrame(inv["line_items"]), num_rows="dynamic", width="stretch",
                                   key=f"{name}-items")
            n = st.columns(5)
            nums = {f: n[i].number_input(f, value=float(inv.get(f) or 0.0), key=f"{name}-{f}", format="%.2f")
                    for i, f in enumerate(["subtotal", "discount", "tax_rate", "tax_amount", "total"])}

            try:
                edited = Invoice.model_validate({**header, **nums, "tax_rate": nums["tax_rate"] or None,
                                                 "line_items": items.dropna(how="all").to_dict("records")})
            except ValidationError as e:
                st.error(f"Schema error: {e.errors()[0]['loc']}: {e.errors()[0]['msg']}")
                st.stop()

            issues = validate(edited)
            st.subheader("Checks")
            if not issues:
                st.success("Line math, subtotal, tax and total all reconcile.")
            for i in issues:
                (st.error if i.severity == "error" else st.warning)(f"**{i.field}**: {i.message}")
            if dup := store.find_duplicate(edited):
                st.error(f"Possible duplicate: already approved as #{dup['id']} ({dup['source_file']}, {dup['approved_at']})")

            note = st.text_input("Reviewer note", placeholder="Needed when you approve despite errors")
            blocked = any(i.severity == "error" for i in issues) and not note.strip()
            a, b = st.columns(2)
            if a.button("Approve", type="primary", disabled=blocked or dup is not None, width="stretch"):
                st.toast(f"Approved as #{store.approve(edited, name, note)}")
                st.rerun()
            b.download_button("Download JSON", edited.model_dump_json(indent=2), file_name=f"{Path(name).stem}.json",
                              width="stretch")

st.divider()
st.subheader("Approved invoices")
rows = store.list()
if rows:
    st.dataframe(rows, width="stretch", hide_index=True)
else:
    st.caption("None yet.")
