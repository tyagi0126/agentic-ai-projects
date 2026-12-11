from __future__ import annotations

import copy
import json

import pytest
from fastapi.testclient import TestClient
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import HumanMessage

from invoice.evaluate import score
from invoice.extract import InvoiceExtractor, load_document, parse_json
from invoice.samples import SAMPLES, _indian
from invoice.schema import Invoice
from invoice.store import InvoiceStore
from invoice.validate import validate

TRUTH = json.loads((SAMPLES / "ground_truth.json").read_text())
CLEAN = "inv_001_acme_cloud_usd.pdf"
BROKEN = "inv_003_northwind_eur_error.pdf"


SEEN: list = []  # prompts received by RecordingFake (a module-level list: pydantic would copy a class attribute)


class RecordingFake(FakeListChatModel):
    """Fake LLM that also records a snapshot of each prompt it receives."""

    def invoke(self, input, *args, **kwargs):  # noqa: A002
        SEEN.append(list(input))
        return super().invoke(input, *args, **kwargs)


def _doc(name):
    return load_document((SAMPLES / name).read_bytes(), name)


def test_routing_text_layer_vs_image_vs_scan():
    assert _doc(CLEAN).kind == "text" and "ACS-2026-10482" in _doc(CLEAN).text
    assert _doc("inv_004_bluefin_receipt.png").kind == "image"
    scan = _doc("inv_005_scanned_kite.pdf")  # a PDF with no text layer must go to vision
    assert scan.kind == "image" and scan.images_b64
    with pytest.raises(ValueError):
        load_document(b"hello", "notes.txt")


def test_layout_text_keeps_table_rows_together():
    text = _doc("inv_002_shakti_traders_inr.pdf").text
    assert any("Steel-toe safety boots" in line and "1,11,000.00" in line for line in text.splitlines())


def test_ground_truth_is_consistent_except_the_planted_error():
    for name, t in TRUTH.items():
        errors = [i for i in validate(Invoice.model_validate(t)) if i.severity == "error"]
        assert bool(errors) == (name == BROKEN), (name, errors)


def test_validator_catches_line_and_total_errors():
    t = copy.deepcopy(TRUTH[CLEAN])
    t["line_items"][0]["amount"] += 10
    fields = {i.field for i in validate(Invoice.model_validate(t))}
    assert {"line_items[0].amount", "subtotal"} <= fields


def test_parse_json_tolerates_fences_and_preamble():
    assert parse_json('Sure!\n```json\n{"a": {"b": 1}}\n``` done') == {"a": {"b": 1}}
    with pytest.raises(ValueError):
        parse_json("no json here")


def test_clean_invoice_auto_approves_in_one_call():
    llm = FakeListChatModel(responses=[json.dumps(TRUTH[CLEAN])])
    res = InvoiceExtractor(llm).extract(_doc(CLEAN))
    assert res.status == "auto_approved" and res.attempts == 1 and res.route == "text"


def test_invalid_json_is_repaired():
    llm = FakeListChatModel(responses=["{not json", json.dumps(TRUTH[CLEAN])])
    res = InvoiceExtractor(llm).extract(_doc(CLEAN))
    assert res.status == "auto_approved" and res.attempts == 2
    assert "invalid output" in res.history[0]


def test_misread_digit_is_fixed_by_the_reread_loop():
    misread = copy.deepcopy(TRUTH[CLEAN])
    misread["total"] = 1068.68  # 1086.68 with two digits transposed
    llm = RecordingFake(responses=[json.dumps(misread), json.dumps(TRUTH[CLEAN])])
    SEEN.clear()
    res = InvoiceExtractor(llm).extract(_doc(CLEAN))
    assert res.status == "auto_approved" and res.attempts == 2
    feedback = SEEN[1][-1].content
    assert "total" in feedback and "keep them exactly as printed" in feedback


def test_genuinely_wrong_invoice_goes_to_human_review():
    llm = FakeListChatModel(responses=[json.dumps(TRUTH[BROKEN])] * 3)
    res = InvoiceExtractor(llm).extract(_doc(BROKEN))
    assert res.status == "needs_review" and res.attempts == 2  # one re-read, then stop: no "fixing" the vendor's error
    assert res.invoice.total == 9691.8  # the printed value is preserved
    assert any(i.field == "total" for i in res.issues)


def test_vision_route_sends_image_to_vision_model():
    text_llm = FakeListChatModel(responses=["SHOULD NOT BE CALLED"])
    vision = RecordingFake(responses=[json.dumps(TRUTH["inv_004_bluefin_receipt.png"])])
    SEEN.clear()
    res = InvoiceExtractor(text_llm, vision).extract(_doc("inv_004_bluefin_receipt.png"))
    assert res.status == "auto_approved" and res.route == "image"
    human: HumanMessage = SEEN[0][1]
    assert human.content[1]["image_url"]["url"].startswith("data:image/png;base64,")


def test_garbage_output_fails_cleanly():
    res = InvoiceExtractor(FakeListChatModel(responses=['{"vendor_name": "x"}'] * 3)).extract(_doc(CLEAN))
    assert res.status == "failed" and res.invoice is None and res.attempts == 3


def test_eval_scoring():
    t = TRUTH[CLEAN]
    assert all(score(t, t).values())
    pred = copy.deepcopy(t) | {"vendor_name": "ACME CLOUD SERVICES, INC", "total": 1.0}
    s = score(pred, t)
    assert s["vendor_name"] and not s["total"]


def test_indian_number_format():
    assert _indian(11100000.5) == "1,11,00,000.50" and _indian(450) == "450.00"


def test_store_blocks_duplicates(tmp_path):
    store = InvoiceStore(tmp_path / "a.db")
    inv = Invoice.model_validate(TRUTH[CLEAN])
    store.approve(inv, CLEAN)
    dupe = inv.model_copy(update={"vendor_name": "ACME Cloud Services, Inc", "invoice_number": "acs 2026 10482"})
    assert store.find_duplicate(dupe)
    with pytest.raises(ValueError):
        store.approve(dupe)


def test_api_extract_and_approve_flow(tmp_path):
    import api

    api.app.dependency_overrides[api.get_extractor] = lambda: InvoiceExtractor(
        FakeListChatModel(responses=[json.dumps(TRUTH[BROKEN])] * 3))
    store = InvoiceStore(tmp_path / "b.db")
    api.app.dependency_overrides[api.get_store] = lambda: store
    client = TestClient(api.app)
    try:
        r = client.post("/extract", files={"file": (BROKEN, (SAMPLES / BROKEN).read_bytes(), "application/pdf")}).json()
        assert r["status"] == "needs_review"
        body = {"invoice": r["invoice"], "source_file": BROKEN}
        assert client.post("/invoices", json=body).status_code == 422  # errors block approval
        assert client.post("/invoices", json=body | {"override_errors": True}).status_code == 422  # override needs a note
        ok = client.post("/invoices", json=body | {"override_errors": True, "reviewer_note": "Vendor confirmed by email"})
        assert ok.status_code == 201
        assert client.post("/invoices", json=body | {"override_errors": True, "reviewer_note": "again"}).status_code == 409
        assert client.post("/extract", files={"file": ("x.txt", b"hi", "text/plain")}).status_code == 415
    finally:
        api.app.dependency_overrides.clear()
