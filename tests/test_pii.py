"""Phase 1 — PII detection + redaction (spec §III.5, Trap 5)."""

from __future__ import annotations

from goldset.pii import PIIMatch, Redactor, _luhn_ok


def test_redacts_email_phone_ssn():
    r = Redactor()
    text = "Email me at jane.doe@example.com or call 415-555-0132; SSN 123-45-6789."
    out, report = r.redact(text)
    assert "jane.doe@example.com" not in out
    assert "[EMAIL]" in out
    assert "[SSN]" in out
    assert "[PHONE]" in out
    assert report.counts.get("EMAIL") == 1
    assert report.counts.get("SSN") == 1
    assert report.total >= 3


def test_credit_card_luhn_gate():
    r = Redactor()
    # 4111 1111 1111 1111 is a valid Luhn test card -> redacted.
    good, rep_good = r.redact("card 4111 1111 1111 1111 on file")
    assert "[CREDIT_CARD]" in good
    assert rep_good.counts.get("CREDIT_CARD") == 1
    # A 16-digit run that fails Luhn is NOT treated as a card (false-positive guard).
    bad, rep_bad = r.redact("order 1234 5678 9012 3456 shipped")
    assert "[CREDIT_CARD]" not in bad
    assert rep_bad.counts.get("CREDIT_CARD") is None


def test_credit_card_does_not_swallow_trailing_word():
    r = Redactor()
    out, _ = r.redact("card 4111 1111 1111 1111 twice")
    # the space and the following word survive — the match ends on the last digit
    assert out == "card [CREDIT_CARD] twice"


def test_luhn_helper():
    assert _luhn_ok("4111111111111111")
    assert not _luhn_ok("1234567890123456")
    assert not _luhn_ok("12345")  # too short


def test_report_never_holds_raw_pii():
    r = Redactor()
    _, report = r.redact("reach me: secret@corp.io")
    # the report exposes counts + type, never the matched value
    assert "secret@corp.io" not in str(report.to_dict())
    assert report.to_dict()["counts"] == {"EMAIL": 1}


def test_overlap_resolution_is_deterministic():
    # An email contains characters that could partially match other patterns; ensure one clean
    # replacement, not nested/overlapping garble.
    r = Redactor()
    out, report = r.redact("x user@host.com x")
    assert out == "x [EMAIL] x"
    assert report.total == 1


def test_none_and_empty_pass_through():
    r = Redactor()
    assert r.redact(None) == (None, r.redact(None)[1])
    out, rep = r.redact("")
    assert out == ""
    assert not rep.found_any


def test_extra_finder_hook_merges_ner_style_matches():
    # Simulate a Presidio-style NER finder contributed via the [pii] extra.
    def fake_ner(text: str) -> list[PIIMatch]:
        idx = text.find("Alice")
        return [PIIMatch("PERSON", idx, idx + 5, "Alice")] if idx >= 0 else []

    r = Redactor(extra_finder=fake_ner)
    out, report = r.redact("Alice logged in from 10.0.0.1")
    assert "[PERSON]" in out
    assert "[IP_ADDRESS]" in out
    assert report.counts.get("PERSON") == 1
