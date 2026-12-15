"""National identifiers and IBANs are masked by shape (CC_LANGFUSE_MASK_COUNTRIES), and the port
reproduces the shared rule it was taken from on every vendored vector."""
from __future__ import annotations

import json
import sys
import types
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Mapping, Tuple

import pytest

VECTORS = Path(__file__).resolve().parents[1] / "fixtures" / "personal-data-vectors.json"


def vectors() -> list:
    return json.loads(VECTORS.read_text(encoding="utf-8"))["cases"]


@pytest.mark.parametrize("case", vectors(), ids=lambda c: c["why"])
def test_port_reproduces_the_shared_rule(hook_module: Any, case: dict) -> None:
    assert hook_module.mask_national(case["text"], ["PT"]) == case["masked"]


def test_the_vectors_exercise_both_outcomes() -> None:
    cases = vectors()
    for token in ("«tax-id»", "«phone»", "«iban»"):
        assert any(token in c["masked"] for c in cases), token
    assert sum(c["masked"] == c["text"] for c in cases) >= 5


def test_separators_are_javascripts_whitespace_exactly(hook_module: Any) -> None:
    # The shared rule is JavaScript: U+FEFF is whitespace there, U+0085 is not. Python's own Unicode
    # `\s` has it the other way round, so the port spells the set out.
    assert hook_module.mask_national("msisdn:\ufeff912345678", ["PT"]) == "msisdn:\ufeff«phone»"
    assert hook_module.mask_national("msisdn:\x85912345678", ["PT"]) == "msisdn:\x85912345678"
    # Digits are ASCII only: Arabic-Indic digits are not a phone.
    assert hook_module.mask_national("msisdn: \u0669\u0661\u0662\u0663\u0664\u0665\u0666\u0667\u0668", ["PT"]).endswith("\u0668")


def test_no_country_masks_no_national_digits(hook_module: Any) -> None:
    text = next(c["text"] for c in vectors() if "«tax-id»" in c["masked"])
    assert hook_module.mask_national(text, []) == text


@dataclass(frozen=True)
class FakeIdentifier:
    trace_id: str
    span_id: str


@dataclass
class FakeSpanData:
    attributes: Mapping[str, Any]


@dataclass
class FakeParams:
    spans: Mapping[Any, FakeSpanData]


@dataclass
class FakePatch:
    set_attributes: Dict[str, Any] = field(default_factory=dict)
    delete_attributes: Tuple[str, ...] = ()


@dataclass
class FakeResult:
    span_patches: Dict[Any, Any]


@pytest.fixture
def langfuse_types_stub(monkeypatch: pytest.MonkeyPatch) -> None:
    mod = types.ModuleType("langfuse.types")
    mod.OtelSpanPatch = FakePatch
    mod.MaskOtelSpansResult = FakeResult
    monkeypatch.setitem(sys.modules, "langfuse.types", mod)


def test_countries_alone_turn_masking_on_and_reach_the_export(hook_module: Any, monkeypatch: pytest.MonkeyPatch, langfuse_types_stub: None) -> None:
    monkeypatch.delenv(hook_module.MASK_FILE_VAR, raising=False)
    monkeypatch.setattr(hook_module, "MASK_EMAILS", False)
    monkeypatch.setattr(hook_module, "MASK_COUNTRIES", ["PT"])
    masker = hook_module.load_value_masker()
    assert masker is not None
    case = next(c for c in vectors() if "«tax-id»" in c["masked"] and "«phone»" in c["masked"])
    ident = FakeIdentifier("a" * 32, "b" * 16)
    result = hook_module.build_mask_otel_spans(masker)(params=FakeParams({ident: FakeSpanData({"langfuse.observation.output": case["text"]})}))
    sent = result.span_patches[ident].set_attributes
    assert sent["langfuse.observation.output"] == case["masked"]
    assert sent[hook_module.MASKING_APPLIED_ATTRIBUTE] is True


def test_an_unknown_country_uploads_nothing(hook_module: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(hook_module.MASK_FILE_VAR, raising=False)
    monkeypatch.setattr(hook_module, "MASK_COUNTRIES", ["ZZ"])
    with pytest.raises(hook_module.MaskUnavailable):
        hook_module.load_value_masker()


def test_off_by_default(hook_module: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(hook_module.MASK_FILE_VAR, raising=False)
    monkeypatch.setattr(hook_module, "MASK_EMAILS", False)
    monkeypatch.setattr(hook_module, "MASK_COUNTRIES", [])
    assert hook_module.load_value_masker() is None
