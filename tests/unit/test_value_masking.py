"""Value masking: no listed value, and with email masking on no email address, reaches an
exported span attribute; masking that is configured but cannot run uploads nothing."""
from __future__ import annotations

import json
import sys
import types
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple

import pytest

# Planted values: fake, and RFC 2606 / example-only.
SECRET = "Pl4nted-Secret-99"
QUOTED = 'Q"uote\\pw99'
EMAIL = "jane.doe@example.com"
LISTED_EMAIL = "listed.person@example.org"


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


@pytest.fixture(autouse=True)
def langfuse_types_stub(monkeypatch: pytest.MonkeyPatch) -> None:
    mod = types.ModuleType("langfuse.types")
    mod.OtelSpanPatch = FakePatch
    mod.MaskOtelSpansResult = FakeResult
    monkeypatch.setitem(sys.modules, "langfuse.types", mod)


def write_mask_file(tmp_path: Path, entries: list) -> Path:
    p = tmp_path / "mask.json"
    p.write_text(json.dumps({"version": 1, "entries": entries}), encoding="utf-8")
    return p


def entries() -> list:
    return [
        {"value": SECRET, "token": "«secret»"},
        {"value": QUOTED, "token": "«secret»"},
        {"value": LISTED_EMAIL, "token": "«email»"},
        {"value": "abc", "token": "«secret»"},  # under the minimum length: ignored
    ]


def load(hook_module: Any, monkeypatch: pytest.MonkeyPatch, path: Optional[Path], emails: bool) -> Any:
    if path is None:
        monkeypatch.delenv(hook_module.MASK_FILE_VAR, raising=False)
    else:
        monkeypatch.setenv(hook_module.MASK_FILE_VAR, str(path))
    monkeypatch.setattr(hook_module, "MASK_EMAILS", emails)
    # The national-id masking is its own switch, read from the environment at import: a session that
    # sets CC_LANGFUSE_MASK_COUNTRIES would otherwise turn masking on under every case here.
    monkeypatch.setattr(hook_module, "MASK_COUNTRIES", [])
    return hook_module.load_value_masker()


def export(hook_module: Any, masker: Any, attributes: Dict[str, Any]) -> Dict[str, Any]:
    """Run the export-stage hook on one span and return the attributes as they would be sent."""
    ident = FakeIdentifier("a" * 32, "b" * 16)
    result = hook_module.build_mask_otel_spans(masker)(params=FakeParams({ident: FakeSpanData(attributes)}))
    out = dict(attributes)
    patch = result.span_patches.get(ident)
    if patch is not None:
        out.update(patch.set_attributes)
    return out


def leaks(sent: Dict[str, Any]) -> bool:
    blob = json.dumps(sent, ensure_ascii=False)
    return any(v in blob for v in (SECRET, "Q\\\"uote", LISTED_EMAIL, EMAIL))


def test_listed_values_are_masked_in_every_attribute(hook_module: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    masker = load(hook_module, monkeypatch, write_mask_file(tmp_path, entries()), emails=True)
    tool_result = json.dumps({"content": json.dumps({"password": SECRET, "q": QUOTED})})
    sent = export(hook_module, masker, {
        "langfuse.observation.input": f"read the flow: password={SECRET}, mail {LISTED_EMAIL}",
        "langfuse.observation.output": tool_result,
        "langfuse.observation.metadata.note": f"reply to {EMAIL}",
        "langfuse.trace.tags": ("ok", f"x-{SECRET}"),
        "langfuse.observation.usage": 12,
    })
    assert not leaks(sent)
    assert "«secret»" in sent["langfuse.observation.input"] and "«email»" in sent["langfuse.observation.input"]
    assert "«secret»" in sent["langfuse.observation.output"]
    assert sent["langfuse.observation.metadata.note"] == "reply to «email»"
    assert sent["langfuse.trace.tags"] == ("ok", "x-«secret»")
    assert sent[hook_module.MASKING_APPLIED_ATTRIBUTE] is True
    assert sent["langfuse.observation.usage"] == 12


def test_a_short_value_and_lookalikes_are_left_alone(hook_module: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    masker = load(hook_module, monkeypatch, write_mask_file(tmp_path, entries()), emails=True)
    text = "abc @nestjs/common user@host «secret» already masked"
    sent = export(hook_module, masker, {"input": text})
    assert sent == {"input": text}


def test_truncation_never_exports_part_of_a_value(hook_module: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    masker = load(hook_module, monkeypatch, write_mask_file(tmp_path, entries()), emails=False)
    monkeypatch.setattr(hook_module, "VALUE_MASKER", masker)
    text = "x" * 10 + SECRET
    head, _ = hook_module.truncate_text(text, max_chars=14)  # the cut would fall inside the value
    assert SECRET[:4] not in head


def test_negative_control_with_masking_off_the_value_is_exported(hook_module: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    assert load(hook_module, monkeypatch, None, emails=False) is None
    monkeypatch.setattr(hook_module, "VALUE_MASKER", None)
    head, _ = hook_module.truncate_text(f"password={SECRET}")
    assert SECRET in head


def test_emails_only_without_a_file(hook_module: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    masker = load(hook_module, monkeypatch, None, emails=True)
    assert export(hook_module, masker, {"i": f"to {EMAIL}"})["i"] == "to «email»"


@pytest.mark.parametrize("content", [None, "not json", json.dumps({"entries": "x"}), json.dumps({"entries": [{"value": 1}]})])
def test_a_configured_but_unusable_file_is_unavailable_and_never_names_a_value(
    hook_module: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, content: Optional[str]
) -> None:
    p = tmp_path / "mask.json"
    if content is not None:
        p.write_text(content, encoding="utf-8")
    with pytest.raises(hook_module.MaskUnavailable) as e:
        load(hook_module, monkeypatch, p, emails=True)
    assert SECRET not in str(e.value)


def test_main_uploads_nothing_and_keeps_state_when_masking_is_unavailable(
    hook_module: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv(hook_module.MASK_FILE_VAR, str(tmp_path / "absent.json"))
    monkeypatch.setattr(hook_module, "get_langfuse_config", lambda: object())
    monkeypatch.setattr(hook_module, "read_hook_payload", lambda: {})
    monkeypatch.setattr(hook_module, "get_session_id_and_transcript_path", lambda _p: ("s1", tmp_path / "t.jsonl"))
    calls = []
    monkeypatch.setattr(hook_module, "create_langfuse_client", lambda *a, **k: calls.append("client"))
    monkeypatch.setattr(hook_module, "emit_new_turns_from_transcript", lambda *a, **k: calls.append("emit"))
    assert hook_module.main() == 0
    assert calls == []


def test_an_exception_in_masking_reaches_the_sdk_which_drops_the_batch(hook_module: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    masker = load(hook_module, monkeypatch, write_mask_file(tmp_path, entries()), emails=False)

    class Boom:
        def items(self):  # noqa: D401 - a batch that cannot be read
            raise RuntimeError("unreadable batch")

    with pytest.raises(RuntimeError):
        hook_module.build_mask_otel_spans(masker)(params=FakeParams(Boom()))  # type: ignore[arg-type]


# ── the status message ────────────────────────────────────────────────────────────────────────
# The SDK sends an ERROR observation's status message twice: as an attribute, which the export
# hook masks, and as the OpenTelemetry span status description, which no export hook can reach.
# So the message is masked where it is built.

def test_a_failed_tool_calls_status_message_is_masked(hook_module: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    masker = load(hook_module, monkeypatch, write_mask_file(tmp_path, entries()), emails=True)
    monkeypatch.setattr(hook_module, "VALUE_MASKER", masker)
    entry = {"is_error": True, "content": [{"type": "text", "text": f"login failed for {LISTED_EMAIL} with {SECRET}; mail {EMAIL}"}]}
    level, message = hook_module.get_tool_result_for_observation(entry).status
    assert level == "ERROR"
    assert not any(v in message for v in (SECRET, LISTED_EMAIL, EMAIL)), message
    assert "«secret»" in message and "«email»" in message


def test_an_api_error_rows_status_message_is_masked(hook_module: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    masker = load(hook_module, monkeypatch, write_mask_file(tmp_path, entries()), emails=False)
    monkeypatch.setattr(hook_module, "VALUE_MASKER", masker)
    row = {"type": "assistant", "isApiErrorMessage": True, "message": {"role": "assistant", "content": [{"type": "text", "text": f"rejected {SECRET}"}]}}
    level, message = hook_module.get_api_error_status(row)
    assert level == "ERROR" and SECRET not in message, message


def test_negative_control_with_masking_off_the_status_message_is_raw(hook_module: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(hook_module, "VALUE_MASKER", None)
    entry = {"is_error": True, "content": f"failed with {SECRET}"}
    assert SECRET in hook_module.get_tool_result_for_observation(entry).status[1]
