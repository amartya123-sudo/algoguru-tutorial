def validate(namespace):
    redact_pii = namespace.get("redact_pii")
    assert callable(redact_pii), "Define a function named 'redact_pii'."
    try:
        sample = (
            "Email alice.chen@acme.io, call (415) 555-0199, "
            "key sk-live-9988776655443322, card 4532-1234-5678-9010."
        )
        res = redact_pii(sample)
        assert isinstance(res, dict), "redact_pii() must return a dictionary."
        redacted = res.get("redacted_text", "")
        counts = res.get("counts", {})
        assert "alice.chen@acme.io" not in redacted and "[REDACTED_EMAIL]" in redacted, "Email must be masked."
        assert "555-0199" not in redacted and "[REDACTED_PHONE]" in redacted, "Phone number must be masked."
        assert "sk-live-9988776655443322" not in redacted and "[REDACTED_API_KEY]" in redacted, "API key must be masked."
        assert "4532-1234-5678-9010" not in redacted and "[REDACTED_CARD]" in redacted, "Card digits must be masked."
        assert counts.get("email") == 1, "Expected counts['email'] == 1."
        assert counts.get("phone") == 1, "Expected counts['phone'] == 1."
        assert counts.get("api_key") == 1, "Expected counts['api_key'] == 1."
        assert counts.get("card") == 1, "Expected counts['card'] == 1."
        assert res.get("total_redacted") == 4, "Expected total_redacted == 4."
        assert res.get("has_pii") is True, "Expected has_pii == True."

        clean = redact_pii("Can I get a refund for order 12345?")
        assert clean.get("total_redacted") == 0 and clean.get("has_pii") is False, "Clean prompt must have 0 redactions."
    except AssertionError:
        raise
    except Exception as exc:
        raise AssertionError(f"PII redaction validation failed: {exc}") from exc
    return "Great work! Deterministic PII scanning and masking passed all checks."
