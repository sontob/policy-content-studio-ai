"""Pydantic v2 domain schema for structured policy fact tables."""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field

FactScope = Literal["key", "few", "head"]
BenefitKind = Literal["품목", "내용", "기준", "한도", "기간", "횟수", "자부담", "규모"]
PaymentKind = Literal["시기", "방식"]


class FactEntry(BaseModel):
    """Single verified policy fact backed by an exact notice quote."""

    text: str = Field(..., min_length=1, max_length=220)
    note: Optional[str] = Field(default=None, max_length=220)
    limits: bool = False
    quote: str = Field(..., min_length=2)
    scope: Optional[FactScope] = None


class FactAmount(FactEntry):
    label: str = Field(default="지원금", min_length=1)


class FactTier(FactEntry):
    who: str = Field(default="대상", min_length=1)


class FactPoint(FactEntry):
    kind: BenefitKind = "내용"
    other: bool = False


class FactPayment(FactEntry):
    kind: PaymentKind = "방식"


class FactExclusion(FactEntry):
    mirrors: Optional[int] = None
    common: bool = False


class FactChannel(FactEntry):
    address: Optional[str] = None


class WhoSection(BaseModel):
    headline: str = Field(..., min_length=1)
    all: list[FactEntry] = Field(default_factory=list)
    any_of: list[FactEntry] = Field(default_factory=list)


class BenefitSection(BaseModel):
    headline: Optional[str] = None
    amount: Optional[FactAmount] = None
    tiers: list[FactTier] = Field(default_factory=list)
    points: list[FactPoint] = Field(default_factory=list)


class ApplySection(BaseModel):
    deadline: Optional[FactEntry] = None
    applicant: Optional[FactEntry] = None
    channels: list[FactChannel] = Field(default_factory=list)
    channels_all: bool = False
    documents: list[FactEntry] = Field(default_factory=list)
    selection: Optional[FactEntry] = None


class PolicyFactTable(BaseModel):
    """Structured fact table extracted from a policy announcement."""

    policy: str = Field(..., min_length=1)
    issuer: Optional[str] = None
    who: WhoSection
    benefit: BenefitSection = Field(default_factory=BenefitSection)
    payment: list[FactPayment] = Field(default_factory=list)
    exclusions: list[FactExclusion] = Field(default_factory=list)
    apply: ApplySection = Field(default_factory=ApplySection)
    notes: list[FactEntry] = Field(default_factory=list)

    def iter_entries(self) -> list[tuple[str, FactEntry]]:
        """Return (field_path, FactEntry) pairs across all sections."""
        entries: list[tuple[str, FactEntry]] = []
        for idx, item in enumerate(self.who.all):
            entries.append((f"who.all[{idx}]", item))
        for idx, item in enumerate(self.who.any_of):
            entries.append((f"who.any_of[{idx}]", item))
        if self.benefit.amount is not None:
            entries.append(("benefit.amount", self.benefit.amount))
        for idx, item in enumerate(self.benefit.tiers):
            entries.append((f"benefit.tiers[{idx}]", item))
        for idx, item in enumerate(self.benefit.points):
            entries.append((f"benefit.points[{idx}]", item))
        for idx, item in enumerate(self.payment):
            entries.append((f"payment[{idx}]", item))
        for idx, item in enumerate(self.exclusions):
            entries.append((f"exclusions[{idx}]", item))
        if self.apply.deadline is not None:
            entries.append(("apply.deadline", self.apply.deadline))
        if self.apply.applicant is not None:
            entries.append(("apply.applicant", self.apply.applicant))
        for idx, item in enumerate(self.apply.channels):
            entries.append((f"apply.channels[{idx}]", item))
        for idx, item in enumerate(self.apply.documents):
            entries.append((f"apply.documents[{idx}]", item))
        if self.apply.selection is not None:
            entries.append(("apply.selection", self.apply.selection))
        for idx, item in enumerate(self.notes):
            entries.append((f"notes[{idx}]", item))
        return entries
