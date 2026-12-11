"""Document → validated ``Invoice``, with a self-correcting loop.

Pipeline:
1. **Route** by content. A PDF with a text layer goes to the text LLM, which is cheap, fast and exact on digits.
   Images and scanned PDFs (no text layer) are rendered to PNG and sent to the vision LLM.
2. **Extract** to JSON that follows the Pydantic schema.
3. **Validate**: schema validation (types, dates, required fields), then deterministic business rules.
4. **Repair**: on a parse or schema failure, or an arithmetic error, the model gets the specific errors and re-reads
   the document. It is told to keep printed values if the document itself is inconsistent, so the loop
   never "fixes" a vendor's mistake into a plausible lie.
5. **Route the result**: clean invoices are ``auto_approved``. Anything with errors goes to ``needs_review`` (human in the loop).
"""

from __future__ import annotations

import base64
import io
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from pydantic import ValidationError

from invoice.schema import Invoice
from invoice.validate import Issue, has_errors, validate

MIN_TEXT_CHARS = 40  # less text than this means the PDF is a scan
MAX_PAGES = 3  # Groq's vision model accepts up to 3 images per request

SYSTEM_PROMPT = """You extract structured data from invoices for an accounts-payable system.
Return ONLY a JSON object that matches this JSON Schema:

{schema}

Rules:
- Copy values exactly as printed. Do NOT correct arithmetic, even if the document's numbers don't add up.
- Numbers are plain JSON numbers: no currency symbols and no thousands separators (₹1,23,450.00 → 123450.0; € 1.150,00 → 1150.0).
- Dates are ISO YYYY-MM-DD. Read ambiguous dates using the document's locale (e.g. an Indian invoice is DD/MM/YYYY).
- The vendor is the party issuing the invoice. The customer is the "Bill to" party.
- Use null for optional fields that are not printed. Never invent values."""


@dataclass
class Document:
    kind: str  # "text" | "image"
    text: str = ""
    images_b64: list[str] = field(default_factory=list)  # PNG/JPEG, base64
    pages: int = 1
    mime: str = "image/png"


@dataclass
class ExtractionResult:
    status: str  # auto_approved | needs_review | failed
    invoice: Optional[Invoice]
    issues: list[Issue]
    attempts: int
    route: str
    latency_ms: int
    raw: str = ""
    history: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {"status": self.status, "route": self.route, "attempts": self.attempts, "latency_ms": self.latency_ms,
                "invoice": self.invoice.model_dump(mode="json") if self.invoice else None,
                "issues": [i.dict() for i in self.issues], "history": self.history}


# ---------------------------------------------------------------------------- loading
def load_document(data: bytes, filename: str) -> Document:
    name = filename.lower()
    if name.endswith(".pdf"):
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(data))
        pages = [_layout_text(p) for p in reader.pages]
        text = "\n\n".join(f"--- page {i + 1} ---\n{t}" for i, t in enumerate(pages))
        if sum(len(t.strip()) for t in pages) >= MIN_TEXT_CHARS:
            return Document("text", text=text, pages=len(reader.pages))
        return Document("image", images_b64=render_pdf(data), pages=len(reader.pages))
    if name.endswith((".png", ".jpg", ".jpeg", ".webp")):
        mime = "image/jpeg" if name.endswith((".jpg", ".jpeg")) else f"image/{name.rsplit('.', 1)[1]}"
        return Document("image", images_b64=[base64.b64encode(data).decode()], mime=mime)
    raise ValueError("Unsupported file type. Use PDF, PNG, JPG or WEBP.")


def _layout_text(page) -> str:
    """Layout mode keeps table rows on one line (description · qty · price · amount), which matters for line items."""
    try:
        raw = page.extract_text(extraction_mode="layout") or ""
    except Exception:  # noqa: BLE001 - some malformed PDFs break layout mode; fall back to plain mode
        raw = page.extract_text() or ""
    return "\n".join(line.rstrip() for line in raw.splitlines() if line.strip())


def render_pdf(data: bytes, scale: float = 2.0) -> list[str]:
    """Render up to MAX_PAGES pages to PNG for the vision model. Also used for the UI preview."""
    import pypdfium2 as pdfium

    pdf = pdfium.PdfDocument(data)
    out = []
    for i in range(min(len(pdf), MAX_PAGES)):
        buf = io.BytesIO()
        pdf[i].render(scale=scale).to_pil().save(buf, format="PNG")
        out.append(base64.b64encode(buf.getvalue()).decode())
    return out


# ---------------------------------------------------------------------------- JSON handling
def parse_json(text: str) -> dict[str, Any]:
    """Pull the first JSON object out of a response, tolerating code fences and preamble."""
    start = text.find("{")
    if start < 0:
        raise ValueError("No JSON object in the response")
    obj, _ = json.JSONDecoder().raw_decode(text[start:])
    if not isinstance(obj, dict):
        raise ValueError("Response JSON is not an object")
    return obj


def _content_of(msg: BaseMessage) -> str:
    c = msg.content
    return c if isinstance(c, str) else "".join(p.get("text", "") for p in c if isinstance(p, dict))


# ---------------------------------------------------------------------------- extractor
class InvoiceExtractor:
    def __init__(self, text_llm: BaseChatModel, vision_llm: Optional[BaseChatModel] = None, max_attempts: int = 3):
        self.text_llm, self.vision_llm, self.max_attempts = text_llm, vision_llm or text_llm, max_attempts
        self.system = SYSTEM_PROMPT.format(schema=json.dumps(Invoice.model_json_schema()))

    def _first_message(self, doc: Document) -> HumanMessage:
        if doc.kind == "text":
            return HumanMessage(content=f"Invoice text (extracted from a PDF):\n\n{doc.text}")
        parts: list[dict[str, Any]] = [{"type": "text", "text": "Extract the invoice in the image(s)."}]
        parts += [{"type": "image_url", "image_url": {"url": f"data:{doc.mime};base64,{b}"}} for b in doc.images_b64[:MAX_PAGES]]
        return HumanMessage(content=parts)

    def extract(self, doc: Document) -> ExtractionResult:
        t0 = time.perf_counter()
        llm = self.text_llm if doc.kind == "text" else self.vision_llm
        messages: list[BaseMessage] = [SystemMessage(self.system), self._first_message(doc)]
        invoice: Optional[Invoice] = None
        issues: list[Issue] = []
        history: list[str] = []
        raw = ""
        rechecked = False
        attempt = 0

        for attempt in range(1, self.max_attempts + 1):
            raw = _content_of(llm.invoke(messages))
            try:
                candidate = Invoice.model_validate(parse_json(raw))
            except (ValueError, ValidationError) as e:
                history.append(f"attempt {attempt}: invalid output: {str(e)[:300]}")
                messages += [AIMessage(raw), HumanMessage(
                    f"Your output was invalid:\n{str(e)[:1500]}\nReturn ONLY the corrected JSON object.")]
                continue

            invoice, issues = candidate, validate(candidate)
            if not has_errors(issues):
                history.append(f"attempt {attempt}: valid, all checks pass")
                break
            if rechecked:  # second reading confirms the numbers, so the document itself is inconsistent
                history.append(f"attempt {attempt}: values confirmed on re-read; flagged for review")
                break
            rechecked = True
            history.append(f"attempt {attempt}: {sum(i.severity == 'error' for i in issues)} arithmetic error(s); asking for a re-read")
            errs = "\n".join(f"- {i.field}: {i.message}" for i in issues if i.severity == "error")
            messages += [AIMessage(raw), HumanMessage(
                "These checks failed:\n" + errs + "\nRe-read the document carefully, especially the digits in those fields. "
                "If you misread something, fix it. If the document really prints these values, keep them exactly as printed. "
                "Return ONLY the JSON object.")]

        if invoice is None:
            status = "failed"
            issues = [Issue("document", "error", "Could not extract a valid invoice")]
        else:
            status = "needs_review" if has_errors(issues) else "auto_approved"
        return ExtractionResult(status, invoice, issues, attempt, doc.kind, int(1000 * (time.perf_counter() - t0)), raw, history)

    def extract_file(self, path: str | Path) -> ExtractionResult:
        p = Path(path)
        return self.extract(load_document(p.read_bytes(), p.name))
