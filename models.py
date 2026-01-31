# src/rfq_agent/models.py

from __future__ import annotations
from typing import List, Optional, Literal
from datetime import date
from pydantic import BaseModel


class RFQItem(BaseModel):
    description: str
    model: Optional[str] = None
    specs: Optional[str] = None
    quantity: int
    unit: str


class Milestone(BaseModel):
    date: date
    description: str


class Timeline(BaseModel):
    delivery_date: date
    milestones: Optional[List[Milestone]] = []


class RFQRequirements(BaseModel):
    procurement_type: Literal["goods", "services"]
    procurement_subcategory: Literal[
        "equipment",
        "materials",
        "professional",
        "operational",
    ]
    items: List[RFQItem]
    timeline: Timeline
    quality_standards: List[str] = []
    special_instructions: List[str] = []

class RFQTemplate(BaseModel):
    template_id: str           # e.g. "rfq_goods"
    file_name: str             # "rfq_goods.md"
    template_title: str        # "Goods Procurement RFQ"
    template_content: str      # full markdown text