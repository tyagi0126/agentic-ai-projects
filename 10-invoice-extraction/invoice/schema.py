"""The target schema. Field descriptions double as extraction instructions for the LLM."""

from __future__ import annotations

from datetime import date
from typing import Optional

from pydantic import BaseModel, Field, field_validator


class LineItem(BaseModel):
    description: str = Field(description="Item or service description as printed")
    quantity: float = Field(description="Quantity; 1 if not printed")
    unit_price: float = Field(description="Price per unit, before tax")
    amount: float = Field(description="Line total as printed (normally quantity × unit_price)")


class Invoice(BaseModel):
    vendor_name: str = Field(description="Company that issued the invoice (the seller)")
    vendor_tax_id: Optional[str] = Field(None, description="Seller's GSTIN / VAT / EIN if printed")
    vendor_address: Optional[str] = None
    customer_name: str = Field(description="Billed-to company or person (the buyer)")
    invoice_number: str
    invoice_date: date = Field(description="Issue date, ISO format YYYY-MM-DD")
    due_date: Optional[date] = Field(None, description="Payment due date, ISO format, if printed")
    po_number: Optional[str] = Field(None, description="Purchase-order reference if printed")
    currency: str = Field(description="ISO 4217 code, e.g. USD, INR, EUR (infer from symbol: $→USD, ₹→INR, €→EUR)")
    line_items: list[LineItem] = Field(min_length=1)
    subtotal: float = Field(description="Sum of line amounts before discount and tax, as printed")
    discount: float = Field(0.0, description="Total discount as a positive number; 0 if none")
    tax_rate: Optional[float] = Field(None, description="Tax rate in percent (18 for 18%), if printed")
    tax_amount: float = Field(0.0, description="Total tax as printed; 0 if none")
    total: float = Field(description="Grand total / amount due, as printed")
    payment_terms: Optional[str] = Field(None, description='e.g. "Net 30"')

    @field_validator("currency")
    @classmethod
    def _upper(cls, v: str) -> str:
        return v.strip().upper()
