# 10 · Invoice Extraction: self-correcting LLM extraction with human-in-the-loop review

Turns PDF and image invoices into **validated, schema-conformant JSON** for an accounts-payable workflow. The
LLM *reads*. **Deterministic code checks** the result. When the numbers don't reconcile, the model **re-reads
the document** with the specific errors, and anything still wrong goes to a **human review queue** instead of
being "fixed" into a plausible lie.

![stack](https://img.shields.io/badge/LLM-Groq%20gpt--oss--120b%20%7C%20qwen3.8--27b%20vision-f55036) ![stack](https://img.shields.io/badge/schema-Pydantic%20v2-e92063) ![stack](https://img.shields.io/badge/API-FastAPI-009688) ![stack](https://img.shields.io/badge/UI-Streamlit%20review%20queue-ff4b4b)

## Pipeline

```mermaid
flowchart LR
    U[PDF / PNG / JPG] --> R{Text layer?}
    R -- yes --> T[pypdf layout text → text LLM<br/>gpt-oss-120b]
    R -- "no (image / scan)" --> V[render pages → vision LLM<br/>qwen3.8-27b · gpt-4.1-mini]
    T & V --> P[Parse JSON → Pydantic Invoice]
    P -- schema error --> F1[feed errors back] --> T & V
    P --> C[Business rules<br/>qty×price · Σ lines · subtotal−discount+tax · tax rate · dates]
    C -- arithmetic error, 1st time --> F2[re-read those fields<br/>keep printed values if the document is wrong] --> T & V
    C -- all pass --> A[auto_approved]
    C -- still failing --> H[needs_review<br/>Streamlit editor]
    H --> D{duplicate?<br/>vendor + number}
    A --> D --> S[(approved.db)]
```

## Design decisions worth discussing

| Decision | Why |
|---|---|
| **Route by text layer**, not file type | Digital PDFs carry exact text. Sending them to a vision model wastes tokens and risks misread digits. A PDF *without* a text layer (a scan) goes to vision automatically. |
| **pypdf `layout` mode** | Plain extraction puts every table cell on its own line. Layout mode keeps `description · qty · price · amount` on one row, which matters for line items. |
| **"Copy as printed, don't correct arithmetic"** | If the LLM silently repairs a vendor's wrong total, AP pays the wrong amount *and* loses the evidence. Extraction and validation are kept separate on purpose. |
| **Exactly one re-read on arithmetic errors** | A transposed digit (1086.68 → 1068.68) gets fixed on the re-read. If the second reading confirms the same numbers, the *document* is wrong, so the loop stops and routes to a human. |
| **Schema errors get their own repair turn** | Bad JSON or a missing required field triggers feedback with the exact Pydantic error, up to `max_attempts=3`. |
| **Overrides need a reviewer note; duplicates are blocked** | Duplicate detection normalises vendor and invoice number (`ACS-2026-10482` = `acs 2026 10482`). That guards against double payment, a classic AP control. |
| **JSON mode, not tool calling** | Works the same across Groq, OpenAI and Ollama, and with vision models. Groq's vision model documents `json_object` mode. |

### Model notes (Dec 2026)
Groq retired the Llama 4 Scout and Maverick vision models in 2026. The default vision model here is Groq's current
multimodal **`qwen/qwen3.8-27b`** (JSON mode, ≤3 images per request). You can switch to OpenAI with
`VISION_PROVIDER=openai` (`gpt-4.1-mini`) or run locally with `VISION_PROVIDER=ollama` (`qwen2.5vl`).

## Sample set (synthetic, fictional companies, with ground truth)

| File | Route | Exercises |
|---|---|---|
| `inv_001_acme_cloud_usd.pdf` | text | US invoice, sales tax 8.25%, PO number |
| `inv_002_shakti_traders_inr.pdf` | text | Indian GST invoice: GSTIN, DD/MM/YYYY, lakh separators (`1,11,000.00`), discount |
| `inv_003_northwind_eur_error.pdf` | text | German number format (`1.150,00`); **the printed total is wrong**, so it must reach review |
| `inv_004_bluefin_receipt.png` | vision | image invoice, GBP, VAT |
| `inv_005_scanned_kite.pdf` | vision | **scanned PDF** with no text layer |

`python -m invoice.samples` regenerates them. `python -m invoice.evaluate` runs the real models against
`ground_truth.json` and reports per-field accuracy, documents fully correct, and routing accuracy (did the bad invoice land in review?).

## How it works

**In short:** Accounts-payable automation: PDFs and photos of invoices become validated JSON. The LLM only
*reads*. **Code checks the maths.** If the numbers don't add up, the model re-reads the document once. If they *still*
don't add up, the invoice itself is wrong, so it goes to a human instead of being silently "fixed".

### One document, step by step
1. **`load_document()`** routes by content:
   - PDF with a text layer → pypdf **layout mode** (keeps table rows on one line) → **text LLM**
   - image or scanned PDF → pypdfium2 renders the pages to PNG → **vision LLM**
2. **Extract**: the system prompt contains the `Invoice` JSON Schema and the rules ("copy as printed, don't fix arithmetic",
   number and date normalisation). JSON mode is on.
3. **Parse and validate**: `parse_json()` salvages the JSON, then `Invoice.model_validate()` checks it with Pydantic.
   - Failure → the exact error is fed back → retry (up to 3 attempts).
4. **Business rules** (`validate()`): quantity × price = line amount; sum of lines = subtotal; subtotal − discount + tax = total; the tax rate matches; the due date ≥ the issue date.
5. **Re-read once** if any rule fails: "check these fields; if the document really prints them, keep them".
   - Fixed → `auto_approved`.
   - Same values again → `needs_review`.
6. **Review UI**: editable fields re-validate live, the duplicate check runs (normalised vendor + invoice number), and overriding
   an error requires a reviewer note → saved to `approved.db`.

### Module map
| File | Responsibility |
|---|---|
| `invoice/schema.py` | `Invoice` / `LineItem` Pydantic models. Field descriptions double as extraction instructions. |
| `invoice/extract.py` | `load_document()`, `render_pdf()`, `parse_json()`, `InvoiceExtractor` (the repair and re-read loop) |
| `invoice/validate.py` | Deterministic business rules → `Issue(field, severity, message)` |
| `invoice/llm.py` | Text and vision model factories (Groq `gpt-oss-120b` / `qwen3.8-27b`, OpenAI, Ollama) |
| `invoice/store.py` | `InvoiceStore`: approved invoices plus duplicate detection |
| `invoice/samples.py` | Generates the 5 synthetic invoices and their ground truth |
| `invoice/evaluate.py` | Field-level accuracy and routing accuracy against ground truth |
| `api.py` / `app.py` | FastAPI (`/extract`, `/validate`, `/invoices`) and the Streamlit review UI |
| `tests/` | 15 tests: routing, repair loop, a misread digit fixed, a real error sent to review, the API approval flow |

### Design Q&A
- **Why not let the LLM fix totals?** If the vendor overcharged, "fixing" it hides the overcharge and you pay the wrong amount.
  Extraction and validation are separate concerns.
- **Why only one re-read?** One re-read catches misreads (a transposed digit). A second identical answer is strong evidence that the
  document itself is inconsistent. More retries just cost money.
- **Text vs vision: why route?** Text layers are exact and cheap. Vision is for scans and photos. Routing on *content*
  (does the PDF have text?) beats routing on file extension.
- **How would you measure it?** Per-field accuracy, "documents fully correct", and routing accuracy (`invoice.evaluate`).

## Run it

```bash
cd 10-invoice-extraction
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env            # GROQ_API_KEY (or OPENAI_API_KEY with LLM_PROVIDER/VISION_PROVIDER=openai)

streamlit run app.py            # review UI. "Offline demo" replays reference JSON with no key
uvicorn api:app --reload        # REST API → http://localhost:8000/docs
python -m invoice.evaluate      # accuracy report against ground truth
```

| Method | Path | Purpose |
|---|---|---|
| POST | `/extract` | multipart file → `{status, route, attempts, invoice, issues, history, duplicate_of}` |
| POST | `/validate` | run business rules on an edited invoice |
| POST | `/invoices` | approve (422 on errors unless `override_errors` + `reviewer_note`; 409 on duplicates) |
| GET | `/invoices` | approved invoices |

## Tests

```bash
pytest -q      # 15 tests, no API key needed
```
The tests cover:
- routing: text vs image vs scanned PDF
- layout text keeps table rows together
- ground-truth integrity
- validators
- JSON-salvage parsing
- **the repair loop**: invalid JSON fixed, a misread digit fixed on re-read, and a genuinely wrong invoice routed to review with the printed value kept
- images reaching the vision model as data URLs
- clean failure on garbage output
- eval scoring
- duplicate blocking
- the full API approve flow: 422 → override needs a note → 201 → 409
